import re
from typing import Any, Protocol, get_args

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
)

from jobmatcher.domain import (
    MAX_SALARY,
    MAX_YEARS_REQUIRED,
    ContractType,
    JobFacts,
    RemotePolicy,
    Seniority,
)
from jobmatcher.ingest.normalize import compact_for_llm
from jobmatcher.llm import LLMClient, complete_validated, strip_fences
from jobmatcher.skills import canonical_skill


class Extractor(Protocol):
    async def extract(self, title: str, location: str | None, text: str) -> JobFacts: ...


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


def _enum(values: tuple[str, ...]) -> dict[str, Any]:
    return _nullable({"type": "string", "enum": list(values)})


_STRINGS = {"type": "array", "items": {"type": "string"}}

COMPACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sen": _enum(get_args(Seniority)),
        "yrs": _nullable({"type": "integer"}),
        "rem": _enum(get_args(RemotePolicy)),
        "city": _nullable({"type": "string"}),
        "smin": _nullable({"type": "integer"}),
        "smax": _nullable({"type": "integer"}),
        "cur": _nullable({"type": "string"}),
        "ct": _enum(get_args(ContractType)),
        "tech": _STRINGS,
        "req": _STRINGS,
        "nice": _STRINGS,
        "lang": _STRINGS,
    },
    "required": [
        "sen",
        "yrs",
        "rem",
        "city",
        "smin",
        "smax",
        "cur",
        "ct",
        "tech",
        "req",
        "nice",
        "lang",
    ],
    "additionalProperties": False,
}

EXTRACTION_SYSTEM = """Extract facts from a job posting as JSON. The job can be in any occupation
(e.g. nurse, cleaner, cook, truck driver, electrician, accountant, teacher, developer). Keys:
sen: junior | medior | senior | staff, only when the title or text names the level
  ("Senior", "Junior", "Medior", "mid-level", "Lead"/"Principal" = staff); never infer it from
  years of experience; "II"/"III" levels are not senior; null when the posting has no levels
yrs: minimum years of experience explicitly required
rem: onsite | hybrid | remote_country (one country) | remote_region (EU, EMEA, time zone) |
  remote_global (anywhere)
city: the office city without district, e.g. "Brno" for "Brno-Bohunice"; null for fully
  remote jobs
smin, smax, cur: monthly or yearly salary numbers as written; null for hourly or daily
  rates; cur is the ISO 4217 code (Kč -> CZK, € -> EUR)
ct: contract type
tech: lowercase skills the job needs or uses: tools, software, machines, licences,
  certificates and qualifications, each as a short name, e.g. python, excel, sap, forklift,
  driving licence c, adr, haccp, atestace, vyhláška 50, first aid; not duties, soft skills
  or spoken languages
req, nice: must-have vs. plus/bonus/preferred/výhodou skills and qualifications, each 1-4
  lowercase words in the posting's language; not sentences, not years
lang: spoken languages required
Use null or [] when the posting does not say."""


_CURRENCY_ALIASES = {
    "kč": "CZK",
    "kc": "CZK",
    ",-": "CZK",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "$": "USD",
    "us$": "USD",
    "£": "GBP",
    "zł": "PLN",
    "zl": "PLN",
    "ft": "HUF",
}


class CompactFacts(BaseModel):
    sen: Seniority | None = None
    yrs: int | None = None
    rem: RemotePolicy | None = None
    city: str | None = None
    smin: int | None = None
    smax: int | None = None
    cur: str | None = None
    ct: ContractType | None = None
    tech: list[str] = Field(default_factory=list)
    req: list[str] = Field(default_factory=list)
    nice: list[str] = Field(default_factory=list)
    lang: list[str] = Field(default_factory=list)

    @field_validator("cur", mode="before")
    @classmethod
    def _iso_currency(cls, value: object) -> str | None:
        # Models copy the symbol from the ad ("Kč", "€"); one bad currency must not throw
        # away every other extracted fact.
        if not isinstance(value, str):
            return None
        code = _CURRENCY_ALIASES.get(value.strip().casefold(), value.strip().upper())
        return code if re.fullmatch(r"[A-Z]{3}", code) else None

    @field_validator("sen", "rem", "ct", mode="wrap")
    @classmethod
    def _known_enum(cls, value: object, handler: ValidatorFunctionWrapHandler) -> str | None:
        try:
            known: str | None = handler(value)
        except ValidationError:
            return None
        return known

    @field_validator("yrs", mode="wrap")
    @classmethod
    def _years_in_range(cls, value: object, handler: ValidatorFunctionWrapHandler) -> int | None:
        return _int_or_none(value, handler, MAX_YEARS_REQUIRED)

    @field_validator("smin", "smax", mode="wrap")
    @classmethod
    def _salary_in_range(cls, value: object, handler: ValidatorFunctionWrapHandler) -> int | None:
        return _int_or_none(value, handler, MAX_SALARY)

    def to_facts(self) -> JobFacts:
        return JobFacts(
            seniority=self.sen,
            years_required_min=self.yrs,
            remote_policy=self.rem,
            office_city=self.city,
            salary_min=self.smin,
            salary_max=self.smax,
            currency=self.cur,
            contract_type=self.ct,
            # One name per skill whatever language the posting used ("průkaz na VZV").
            tech_stack=list(dict.fromkeys(canonical_skill(t) or t for t in self.tech)),
            required_skills=self.req,
            nice_to_have_skills=self.nice,
            languages_required=self.lang,
        )


def _int_or_none(value: object, handler: ValidatorFunctionWrapHandler, upper: int) -> int | None:
    try:
        number = handler(value)
    except ValidationError:
        return None
    return number if isinstance(number, int) and 0 <= number <= upper else None


def parse_compact(raw: str) -> JobFacts:
    return CompactFacts.model_validate_json(strip_fences(raw)).to_facts()


def extraction_prompt(title: str, location: str | None, text: str) -> str:
    return f"Title: {title}\nLocation: {location or 'n/a'}\n\n{compact_for_llm(text)}"


# The JSON itself is ~120 tokens; reasoning models (gpt-oss) think first and need headroom,
# otherwise the answer is cut off and every posting falls back to heuristics.
EXTRACTION_MAX_TOKENS = 1024
# Stored per job; bump it when EXTRACTION_SYSTEM or the schema changes so that
# `reextract --outdated` redoes the jobs extracted with an older version.
EXTRACTION_VERSION = 1


def extracted_columns(facts: JobFacts) -> dict[str, Any]:
    """The job columns of facts the LLM extracted with the current prompt."""
    columns = facts.model_dump(exclude={"languages_required"})
    return columns | {
        "extraction_status": "ok",
        "extraction_version": EXTRACTION_VERSION,
        "extraction_attempts": 0,
        "extraction_retry_at": None,
    }


class LLMExtractor:
    def __init__(self, llm: LLMClient, system: str = EXTRACTION_SYSTEM) -> None:
        self.llm = llm
        self.system = system

    async def extract(self, title: str, location: str | None, text: str) -> JobFacts:
        return await complete_validated(
            self.llm,
            system=self.system,
            user=extraction_prompt(title, location, text),
            schema=COMPACT_SCHEMA,
            max_tokens=EXTRACTION_MAX_TOKENS,
            parse=parse_compact,
        )
