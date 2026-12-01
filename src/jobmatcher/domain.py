from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Seniority = Literal["junior", "medior", "senior", "staff"]
RemotePolicy = Literal["onsite", "hybrid", "remote_country", "remote_region", "remote_global"]
ContractType = Literal["employment", "contract", "freelance"]
# `heuristic`: indexed without a model, so the facts are keyword heuristics only.
ExtractionStatus = Literal["ok", "pending", "fallback", "batch_failed", "heuristic"]
MAX_YEARS_REQUIRED = 30
# A CV's total experience; above it the number is a misread date, not a career.
MAX_EXPERIENCE_YEARS = 60.0
MAX_SALARY = 2_147_483_647
CONTRACT_VERSION = 1
# Job boards often carry only a stub of an ad that links to the employer's career site
# (jobs.cz -> a JavaScript page); a copy shorter than this loses to a full duplicate.
THIN_DESCRIPTION_CHARS = 300
# JobIngestor's kinds that read an employer's own applicant tracking system; the others
# (jobscz, remotive, remoteok, arbeitnow, rss, jsonld, sitemap and any new kind) carry ads of
# many employers. The employer's copy of a duplicate is the one shown.
EMPLOYER_SOURCE_KINDS = frozenset(
    {
        "ashby",
        "bamboohr",
        "breezy",
        "greenhouse",
        "lever",
        "personio",
        "pinpoint",
        "recruitee",
        "smartrecruiters",
        "teamtailor",
        "workable",
        "workday",
    }
)
# A crawl time further ahead than this is producer clock skew (or local time sent as naive
# UTC); stored as is, it would make every later event of the job look stale.
MAX_CLOCK_SKEW = timedelta(minutes=5)
# Bounds of an inbound event, well inside what Postgres can index (a btree row ends near
# 2,700 bytes): keys and links beyond them are refused, free text is cut.
MAX_KEY_CHARS = 200
MAX_NAME_CHARS = 300
MAX_URL_CHARS = 2048
MAX_DESCRIPTION_HTML_CHARS = 500_000
# Text kept of a description after HTML is stripped; heuristics and chunking read all of it.
MAX_DESCRIPTION_CHARS = 50_000


def without_nul(value: Any) -> Any:
    """Postgres text cannot hold NUL, which valid JSON ("\\u0000") and scraped HTML can."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [without_nul(v) for v in value]
    return value


class NulFree(BaseModel):
    @field_validator("*", mode="before")
    @classmethod
    def _strip_nul(cls, value: Any) -> Any:
        return without_nul(value)


class InboundEvent(NulFree):
    """Fields every inbound event may carry. All optional, so producers that predate them
    keep working; unknown fields are ignored so producers can add fields first."""

    schema_version: int = Field(default=CONTRACT_VERSION, ge=1)
    event_id: str | None = Field(default=None, max_length=200)
    crawled_at: datetime | None = Field(
        default=None, description="When JobIngestor fetched the data; orders stale redeliveries"
    )

    @field_validator("crawled_at")
    @classmethod
    def _utc_not_in_future(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        now = datetime.now(UTC)
        return now if value > now + MAX_CLOCK_SKEW else value


class RawPosting(InboundEvent):
    """Body of a `job.discovered` message, as published by JobIngestor."""

    kind: str = Field(max_length=MAX_KEY_CHARS)
    company: str = Field(max_length=MAX_NAME_CHARS)
    # Source this posting was crawled from, when it differs from the employer (job boards
    # list many employers under one configured source). Defaults to ``company``.
    source: str | None = Field(default=None, max_length=MAX_NAME_CHARS)
    external_id: str = Field(max_length=MAX_KEY_CHARS)
    url: str = Field(max_length=MAX_URL_CHARS)
    title: str = Field(max_length=MAX_NAME_CHARS)
    location: str | None = Field(
        description=f"Cut to {MAX_NAME_CHARS} characters; a list of many offices may be longer"
    )
    description_html: str = Field(
        description=f"Cut to {MAX_DESCRIPTION_HTML_CHARS} characters (inline images and styles)"
    )

    @field_validator("location")
    @classmethod
    def _cut_location(cls, value: str | None) -> str | None:
        return None if value is None else value[:MAX_NAME_CHARS]

    @field_validator("description_html")
    @classmethod
    def _cut_description(cls, value: str) -> str:
        return value[:MAX_DESCRIPTION_HTML_CHARS]


class SourceCrawled(InboundEvent):
    """Body of a `source.crawled` message: the external ids one crawl of a source listed."""

    kind: str = Field(max_length=MAX_KEY_CHARS)
    source: str = Field(max_length=MAX_NAME_CHARS)
    scope: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="The ingestor search that crawled the listing, e.g. jobscz-lekar-brno, when "
        "several share `source`; a complete listing closes only jobs no scope still lists. "
        "Missing means `source`.",
    )
    external_ids: list[str] = Field(
        description=f"Ids longer than {MAX_KEY_CHARS} characters are dropped: no posting has one"
    )
    complete: bool

    @field_validator("external_ids")
    @classmethod
    def _storable_ids(cls, ids: list[str]) -> list[str]:
        # Kept, an id past the index row limit would fail the listing on every retry.
        return [i for i in ids if len(i) <= MAX_KEY_CHARS]

    @property
    def listing_scope(self) -> str:
        return self.scope or self.source


EVENT_VERSION = 1
JOB_CREATED = "job.created"
JOB_UPDATED = "job.updated"
JOB_CLOSED = "job.closed"


class JobChanged(BaseModel):
    """`data` of job.created / job.updated: the job is searchable in its new version."""

    job_id: int
    kind: str
    source: str
    external_id: str
    url: str


class JobClosed(BaseModel):
    """`data` of job.closed: the job left its source's listing."""

    job_id: int
    external_id: str


class EventEnvelope[DataT](BaseModel):
    """CloudEvents-like wrapper of every event JobMatcher publishes. ``event_id`` is stable
    across redeliveries, so consumers deduplicate on it."""

    event_id: str
    type: str
    version: int = EVENT_VERSION
    occurred_at: datetime
    data: DataT


class JobFacts(NulFree):
    seniority: Seniority | None = None
    years_required_min: int | None = Field(default=None, ge=0, le=MAX_YEARS_REQUIRED)
    remote_policy: RemotePolicy | None = None
    office_city: str | None = None
    salary_min: int | None = Field(default=None, ge=0, le=MAX_SALARY)
    salary_max: int | None = Field(default=None, ge=0, le=MAX_SALARY)
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    contract_type: ContractType | None = None
    tech_stack: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    languages_required: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Chunk:
    ord: int
    section: str | None
    content: str
