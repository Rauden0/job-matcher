import time
from typing import Any

import pytest
from pydantic import ValidationError

from jobmatcher.domain import JobFacts
from jobmatcher.errors import ExtractionError
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.extraction import COMPACT_SCHEMA, EXTRACTION_SYSTEM, LLMExtractor

TEXT = """We are a hybrid team in Brno.
## Requirements
- 3+ years of Python (FastAPI or Django)
- PostgreSQL, RabbitMQ, Docker
"""


class ScriptedLLM:
    caches_prompts = False

    def __init__(self, *outputs: str) -> None:
        self.outputs = list(outputs)
        self.prompts: list[str] = []
        self.schemas: list[dict[str, Any]] = []

    async def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 512
    ) -> str:
        self.prompts.append(user)
        self.schemas.append(schema)
        return self.outputs.pop(0)

    async def create_message(self, **_: object) -> None:
        raise NotImplementedError


@pytest.mark.asyncio
async def test_heuristic_extractor() -> None:
    facts = await HeuristicExtractor().extract("Medior Python Developer", "Brno", TEXT)
    assert facts.seniority == "medior"
    assert facts.years_required_min == 3
    assert facts.remote_policy == "hybrid"
    assert facts.office_city == "Brno"
    assert {"python", "fastapi", "postgresql", "rabbitmq", "docker"} <= set(facts.tech_stack)
    assert "go" not in facts.tech_stack


CZECH_DRIVER = """Turnusy 3/1 týdny, práce na místě v našem depu.
## Požadujeme
- Řidičský průkaz sk. C+E, profesní průkaz (kód 95)
- ADR výhodou
- Praxe 2 roky
## Nabízíme
- HPP, diety
"""


@pytest.mark.asyncio
async def test_heuristic_extracts_licences_from_a_czech_posting() -> None:
    facts = await HeuristicExtractor().extract("Řidič MKD", "Plzeň, Czechia", CZECH_DRIVER)
    assert facts.seniority is None
    assert facts.years_required_min == 2
    assert facts.remote_policy == "onsite"
    assert facts.office_city == "Plzeň"
    assert facts.contract_type == "employment"
    assert set(facts.tech_stack) == {"driving licence ce", "code 95", "adr"}


@pytest.mark.parametrize(
    "title",
    ["Pracovník v sociálních službách – domov pro seniory", "Warehouse Staff", "Midwife"],
)
@pytest.mark.asyncio
async def test_heuristic_seniority_needs_a_level_word(title: str) -> None:
    assert (await HeuristicExtractor().extract(title, None, "")).seniority is None


@pytest.mark.asyncio
async def test_heuristic_seniority_levels() -> None:
    extract = HeuristicExtractor().extract
    assert (await extract("Staff Software Engineer", None, "")).seniority == "staff"
    assert (await extract("Mid-level Accountant", None, "")).seniority == "medior"
    assert (await extract("Senior účetní", None, "")).seniority == "senior"


@pytest.mark.parametrize(
    ("text", "contract"),
    [
        ("100% remote, 12 months B2B contract.", "contract"),
        ("Fully remote, freelance contract.", "freelance"),
        ("Spolupráce na IČO.", "contract"),
        ("Nabízíme HPP nebo DPP.", "employment"),
        ("3+ years of B2B sales", None),
    ],
)
@pytest.mark.asyncio
async def test_heuristic_contract_type(text: str, contract: str | None) -> None:
    assert (await HeuristicExtractor().extract("Job", None, text)).contract_type == contract


@pytest.mark.asyncio
async def test_llm_skills_are_folded_into_canonical_names() -> None:
    llm = ScriptedLLM(
        '{"sen": null, "yrs": null, "rem": null, "city": null, "smin": null, "smax": null,'
        ' "cur": null, "ct": null, "tech": ["Průkaz na VZV", "forklift", "wms"],'
        ' "req": [], "nice": [], "lang": []}'
    )
    facts = await LLMExtractor(llm).extract("Skladník", "Ostrava", "text")
    assert facts.tech_stack == ["forklift", "wms"]


def test_prompt_is_not_limited_to_software() -> None:
    assert "any occupation" in EXTRACTION_SYSTEM
    assert "driving licence c" in EXTRACTION_SYSTEM


@pytest.mark.asyncio
async def test_llm_extractor_retries_with_validation_error() -> None:
    llm = ScriptedLLM(
        '{"tech": "go"}',
        '```json\n{"sen": "senior", "yrs": 5}\n```',
    )
    facts = await LLMExtractor(llm).extract("Senior Dev", None, "text")
    assert facts == JobFacts(seniority="senior", years_required_min=5)
    assert "Previous output was invalid" in llm.prompts[1]


@pytest.mark.asyncio
async def test_llm_extractor_raises_after_two_invalid_outputs() -> None:
    llm = ScriptedLLM("not json", "still not json")
    with pytest.raises(ExtractionError):
        await LLMExtractor(llm).extract("Junior Dev", "Prague", "1 year of Go")


@pytest.mark.asyncio
async def test_heuristic_reads_singular_year() -> None:
    facts = await HeuristicExtractor().extract("Junior Dev", "Prague", "1 year of Go")
    assert facts.seniority == "junior"
    assert facts.years_required_min == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["\n", "\n \t"], ids=repr)
async def test_a_number_before_a_long_blank_run_is_read_in_linear_time(blank: str) -> None:
    # A failed match after `\s*\+?\s*` tried every split of the run: 9,000 characters took 7 s.
    extract = HeuristicExtractor().extract
    started = time.perf_counter()
    unmatched = await extract("Developer", None, "5" + blank * 20_000 + "Python")
    assert time.perf_counter() - started < 1.0
    assert unmatched.years_required_min is None
    matched = await extract("Developer", None, "5" + blank * 20_000 + "years of Python")
    assert matched.years_required_min == 5


@pytest.mark.asyncio
async def test_compact_keys_map_to_job_facts() -> None:
    llm = ScriptedLLM(
        '{"sen": "medior", "yrs": 3, "rem": "hybrid", "city": "Brno", "smin": 80000,'
        ' "smax": 100000, "cur": "CZK", "ct": "employment", "tech": ["python"],'
        ' "req": ["python"], "nice": ["go"], "lang": ["english"]}'
    )
    facts = await LLMExtractor(llm).extract("Dev", "Brno", "text")
    assert facts.salary_max == 100000 and facts.currency == "CZK"
    assert facts.nice_to_have_skills == ["go"]
    assert llm.schemas[0] is COMPACT_SCHEMA


def test_compact_schema_requires_every_key() -> None:
    assert set(COMPACT_SCHEMA["required"]) == set(COMPACT_SCHEMA["properties"])
    assert COMPACT_SCHEMA["additionalProperties"] is False


@pytest.mark.parametrize(
    ("written", "iso"),
    [("Kč", "CZK"), ("czk", "CZK"), ("€", "EUR"), ("£", "GBP"), ("usd", "USD"), ("k", None)],
)
def test_currency_symbols_become_iso_codes_instead_of_failing(
    written: str, iso: str | None
) -> None:
    from jobmatcher.ingest.extraction import parse_compact

    facts = parse_compact(f'{{"smin": 38000, "cur": "{written}", "yrs": 2}}')
    assert facts.currency == iso
    assert facts.years_required_min == 2


@pytest.mark.parametrize(
    "bad",
    ['"yrs": 99', '"yrs": -1', '"smin": -5', '"smax": 3000000000', '"yrs": "many"'],
)
def test_out_of_range_number_drops_only_that_field(bad: str) -> None:
    from jobmatcher.ingest.extraction import parse_compact

    facts = parse_compact(f'{{"sen": "senior", "tech": ["go"], "cur": "EUR", {bad}}}')
    assert facts.seniority == "senior"
    assert facts.tech_stack == ["go"]
    assert facts.currency == "EUR"
    assert facts.years_required_min is None
    assert facts.salary_min is None and facts.salary_max is None


@pytest.mark.parametrize(
    "bad",
    ['"sen": "lead"', '"rem": "flexible"', '"ct": "internship"', '"sen": 3', '"rem": ["remote"]'],
)
def test_unknown_enum_value_drops_only_that_field(bad: str) -> None:
    from jobmatcher.ingest.extraction import parse_compact

    facts = parse_compact(
        f'{{"sen": "senior", "rem": "hybrid", "ct": "contract", "yrs": 3, {bad}}}'
    )
    assert facts.years_required_min == 3
    field = {"sen": "seniority", "rem": "remote_policy", "ct": "contract_type"}[bad[1:4].strip('"')]
    assert getattr(facts, field) is None
    kept = {"seniority": "senior", "remote_policy": "hybrid", "contract_type": "contract"}
    del kept[field]
    assert {name: getattr(facts, name) for name in kept} == kept


def test_salary_above_int4_is_rejected_by_job_facts() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        JobFacts(salary_max=2_147_483_648)


@pytest.mark.asyncio
async def test_heuristic_ignores_implausible_years() -> None:
    facts = await HeuristicExtractor().extract("Dev", None, "Jsme 50 let na trhu.")
    assert facts.years_required_min is None


@pytest.mark.parametrize("raw", ["```json", "```", '```json\n{"sen": "senior"'])
def test_truncated_fenced_output_is_a_validation_error(raw: str) -> None:
    from jobmatcher.ingest.extraction import parse_compact

    with pytest.raises(ValidationError):
        parse_compact(raw)


def test_fenced_output_is_parsed() -> None:
    from jobmatcher.ingest.extraction import parse_compact

    assert parse_compact('```json\n{"sen": "senior"}\n```').seniority == "senior"
