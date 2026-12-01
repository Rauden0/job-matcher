import re
import uuid
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.cv.fit import compare_job, fit_summaries, job_sections
from jobmatcher.cv.profile import CvProfile
from jobmatcher.db import cache_store
from jobmatcher.db.models import Cv, Job
from jobmatcher.errors import ToolError
from jobmatcher.search.embeddings import Embedder
from jobmatcher.search.hybrid import SearchFilters, SearchHit, search_jobs
from jobmatcher.untrusted import strip_role_markers

MAX_K = 6
REMOTE_POLICIES = ["remote_country", "remote_region", "remote_global"]
MAX_JOB_ID = 2**63 - 1
MAX_QUERY_CHARS = 500

JobId = Annotated[int, Field(ge=1, le=MAX_JOB_ID)]


class SearchJobsInput(SearchFilters):
    """Bounded like /jobs/search, so a model or an MCP client cannot send a huge query to the
    embedder and full-text search."""

    query: str = Field(
        max_length=MAX_QUERY_CHARS,
        description="What to look for, in natural language or keywords: occupation, skills, "
        "licences or certificates (e.g. 'zdravotní sestra', 'forklift', 'ŘP sk. C')",
    )
    city: str | None = Field(
        default=None, max_length=100, description=SearchFilters.model_fields["city"].description
    )
    tech: list[Annotated[str, Field(max_length=50)]] | None = Field(
        default=None, max_length=10, description=SearchFilters.model_fields["tech"].description
    )
    # No schema maximum: models like to ask for 10 and providers reject schema violations.
    # The value is clamped instead.
    k: int = Field(default=5, ge=1)


# The model gets `where` and its own fit instead, as its prompts and evals were made with.
_NOT_FOR_THE_MODEL = {"location", "remote_policy", "score", "fit"}


class JobIdInput(BaseModel):
    job_id: JobId


class CitedJob(TypedDict):
    """How a client names a link to a job: as the job's row has it, never as an answer
    worded it."""

    url: str
    title: str
    company: str


def _cited(job: Job) -> CitedJob:
    return {"url": job.url, "title": job.title, "company": job.company}


def _job_id_schema(title: str) -> dict[str, Any]:
    """Each tool keeps its own schema title, as the models were prompted with."""
    return {**JobIdInput.model_json_schema(), "title": title}


class Toolbox:
    def __init__(self, session: AsyncSession, embedder: Embedder, cv_id: uuid.UUID | None):
        self.session = session
        self.embedder = embedder
        self.cv_id = cv_id
        self.seen_urls: set[str] = set()
        # By URL, what `cache_store.cited_jobs` said when a tool first read the job.
        self.read_jobs: dict[str, list[list[Any]]] = {}
        # By URL, the job as a tool first returned it.
        self.named_jobs: dict[str, CitedJob] = {}
        self._cv_cache: Cv | None = None

    @staticmethod
    def definitions() -> list[dict[str, Any]]:
        return [
            {
                "name": "search_jobs",
                "description": "Hybrid search over open job postings with optional hard filters. "
                "Returns ranked jobs with a matching snippet.",
                "input_schema": SearchJobsInput.model_json_schema(),
            },
            {
                "name": "get_job",
                "description": "Full posting text and extracted facts for one job.",
                "input_schema": _job_id_schema("GetJobInput"),
            },
            {
                "name": "compare_with_cv",
                "description": "Compare one job with the user's CV: matched skills, missing "
                "required and nice-to-have skills (tools, licences, certificates, "
                "qualifications), years gap and location fit.",
                "input_schema": _job_id_schema("CompareInput"),
            },
        ]

    async def call(self, name: str, raw_input: dict[str, Any]) -> Any:
        handler = {
            "search_jobs": self.search_jobs,
            "get_job": self.get_job,
            "compare_with_cv": self.compare_with_cv,
        }.get(name)
        if handler is None:
            raise ToolError(f"unknown tool {name!r}")
        try:
            return await handler(raw_input)
        finally:
            # Ends the read-only transaction, so the pooled connection is not held while the
            # model thinks between rounds; the session opens a new one on the next call.
            await self.session.close()

    async def open_jobs(self, urls: list[str]) -> dict[str, CitedJob]:
        """The open, canonical jobs at these URLs, by URL: links an answer can repeat from an
        earlier turn without a tool returning them again."""
        try:
            rows = await cache_store.open_jobs_at(self.session, urls)
        finally:
            await self.session.close()
        jobs: dict[str, CitedJob] = {}
        for url, title, company in rows:
            jobs.setdefault(url, {"url": url, "title": title, "company": company})
        return jobs

    async def search_jobs(self, raw: dict[str, Any]) -> list[dict[str, Any]]:
        args = SearchJobsInput.model_validate(raw)
        filters = SearchFilters.model_validate(args.model_dump(exclude={"query", "k"}))
        tagged = await self._ranked(args.query, filters, min(args.k, MAX_K))
        await self._remember(
            [{"url": h.url, "title": h.title, "company": h.company} for h, _ in tagged]
        )
        fits = await self._fit_summaries([h.job_id for h, _ in tagged])
        # Snippets are for the model to judge relevance; keep them short to save tokens.
        return [
            {
                **h.model_dump(exclude=_NOT_FOR_THE_MODEL),
                # One ready-made label, so the model cannot pair a location with the wrong
                # work mode (it labelled a Brno hybrid job "remote" when given both fields).
                "where": _where(h.location, h.remote_policy),
                "snippet": h.snippet[:200],
                **({"group": g} if g else {}),
                **({"fit": fits[h.job_id]} if h.job_id in fits else {}),
            }
            for h, g in tagged
        ]

    async def _remember(self, jobs: list[CitedJob]) -> None:
        urls = [job["url"] for job in jobs]
        self.seen_urls.update(urls)
        for job in jobs:
            self.named_jobs.setdefault(job["url"], job)
        rows = await cache_store.cited_jobs(self.session, urls)
        for url in urls:
            self.read_jobs.setdefault(url, [row for row in rows if row[0] == url])

    async def _ranked(
        self, query: str, filters: SearchFilters, k: int
    ) -> list[tuple[SearchHit, str | None]]:
        wants_remote = not filters.remote_policy or any(
            p.startswith("remote") for p in filters.remote_policy
        )
        if not (filters.city and wants_remote):
            hits = await search_jobs(self.session, self.embedder, query, filters, k=k)
            return [(h, None) for h in hits]
        # "In <city> or remote": local jobs are ranked on their own and come first, remote ones
        # only fill what is left. Mixed together, remote postings from large companies (long,
        # keyword-rich descriptions) push the jobs in the user's own city out of the results.
        local_filters = filters.model_copy(update={"remote_policy": None})
        local = await search_jobs(
            self.session, self.embedder, query, local_filters, k=k, strict=True
        )
        tagged: list[tuple[SearchHit, str | None]] = [(h, "local") for h in local]
        if len(local) >= k:
            return tagged
        remote_policies = [
            p for p in (filters.remote_policy or REMOTE_POLICIES) if p.startswith("remote")
        ]
        remote_filters = filters.model_copy(update={"city": None, "remote_policy": remote_policies})
        # Strict here too: a job elsewhere that does not state its work mode may well be
        # on-site there, so it is neither local nor remote.
        # k rather than the free slots: a remote job based in the city is already in the local
        # group and must not use one of them up.
        remote = await search_jobs(
            self.session, self.embedder, query, remote_filters, k=k, strict=True
        )
        local_ids = {h.job_id for h in local}
        added = [(h, "remote") for h in remote if h.job_id not in local_ids]
        return tagged + added[: k - len(local)]

    async def _fit_summaries(self, job_ids: list[int]) -> dict[int, dict[str, Any]]:
        """Short CV fit per search hit, so the model can rank and explain gaps for every job
        without a compare_with_cv round trip each (rounds are the scarce resource)."""
        cv = await self._cv()
        if cv is None:
            return {}
        return await fit_summaries(self.session, cv, job_ids)

    async def _cv(self) -> Cv | None:
        if self.cv_id is None:
            return None
        if self._cv_cache is None:
            self._cv_cache = await self.session.get(Cv, self.cv_id)
        return self._cv_cache

    async def _job(self, job_id: int) -> Job:
        job = await self.session.get(Job, job_id)
        if job is None:
            raise ToolError(f"job {job_id} does not exist")
        return job

    async def get_job(self, raw: dict[str, Any]) -> dict[str, Any]:
        job = await self._job(JobIdInput.model_validate(raw).job_id)
        await self._remember([_cited(job)])
        return {
            "job_id": job.id,
            "title": job.title,
            "company": job.company,
            "url": job.url,
            "location": job.location_raw,
            "status": job.status,
            "seniority": job.seniority,
            "years_required_min": job.years_required_min,
            "remote_policy": job.remote_policy,
            "salary": [job.salary_min, job.salary_max, job.currency],
            # Named tech_stack for history; holds any skill, tool, licence or certificate.
            "tech_stack": job.tech_stack,
            "required_skills": job.required_skills,
            "nice_to_have_skills": job.nice_to_have_skills,
            "description": job.description[:3000],
        }

    async def compare_with_cv(self, raw: dict[str, Any]) -> dict[str, Any]:
        cv = await self._cv()
        if cv is None:
            raise ToolError("no CV uploaded in this conversation")
        job = await self._job(JobIdInput.model_validate(raw).job_id)
        await self._remember([_cited(job)])

        sections = await job_sections(self.session, [job.id])
        return {
            "job_id": job.id,
            "title": job.title,
            "url": job.url,
            "where": _where(job.location_raw, job.remote_policy),
            **compare_job(cv, job, sections),
            # Stated explicitly so the model does not claim the CV lacks skills it has.
            "cv_skills": CvProfile.model_validate(cv.profile).skills,
        }


_WORK_MODE = {
    "onsite": "on-site",
    "hybrid": "hybrid",
    "remote_country": "remote within one country",
    "remote_region": "remote within a region",
    "remote_global": "remote from anywhere",
}


def _where(location: str | None, remote_policy: str | None) -> str:
    mode = _WORK_MODE.get(remote_policy or "", "work mode not stated")
    return f"{location or 'location not stated'} · {mode}"


_LINK_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def without_links(value: Any, key: str = "") -> Any:
    """Links in posting text replaced; the jobs' own `url` fields are kept."""
    if isinstance(value, dict):
        return {k: without_links(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [without_links(v, key) for v in value]
    if isinstance(value, str) and key != "url":
        return _LINK_RE.sub("[link]", value)
    return value


def describe(exc: ValidationError) -> str:
    """Field names and messages only: pydantic's default text repeats the rejected input."""
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
    )


def as_untrusted_data(value: Any) -> Any:
    """Tool output for a client outside the agent loop: the treatment the loop gives posting
    text, applied to every string so structured results are clean too."""
    return _strip_strings(without_links(value))


def _strip_strings(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_strings(v) for v in value]
    if isinstance(value, str):
        return strip_role_markers(value)
    return value
