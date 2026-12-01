from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import ColumnElement, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.db import cache_store
from jobmatcher.db.models import EMBEDDING_DIM, Job, JobChunk, Outbox
from jobmatcher.domain import JobFacts, RawPosting
from jobmatcher.errors import BudgetExceeded, LLMError
from jobmatcher.ingest import reextract
from jobmatcher.ingest.extraction import EXTRACTION_VERSION
from jobmatcher.ingest.indexer import Indexer
from jobmatcher.ingest.job_profile import embed_profile, write_llm_facts
from jobmatcher.search.embeddings import HashingEmbedder

POSTING = RawPosting(
    kind="greenhouse",
    company="acme",
    external_id="1",
    url="https://example.com/1",
    title="Senior Python Developer",
    location="Brno",
    description_html="<p>Hybrid. 5+ years of Python and PostgreSQL.</p>",
)


class DownExtractor:
    async def extract(self, title: str, location: str | None, text: str) -> JobFacts:
        raise LLMError("connection refused")


class BrokeExtractor:
    async def extract(self, title: str, location: str | None, text: str) -> JobFacts:
        raise BudgetExceeded("extraction", 24.0, 24.0)


async def test_fallback_on_a_spent_budget_costs_the_posting_no_attempt(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await Indexer(sessionmaker, BrokeExtractor(), HashingEmbedder(EMBEDDING_DIM)).index(POSTING)

    job = await stored(sessionmaker)
    assert (job.extraction_status, job.extraction_attempts) == ("fallback", 0)


class CompactJsonLLM:
    caches_prompts = False

    async def complete_json(self, **_: Any) -> str:
        return '{"sen": "senior", "yrs": 5, "rem": "hybrid", "req": ["python", "postgresql"]}'


@pytest.fixture(autouse=True)
def hashing_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reextract, "get_embedder", lambda: HashingEmbedder(EMBEDDING_DIM))


async def stored(sm: async_sessionmaker[AsyncSession]) -> Job:
    async with sm() as session:
        return (await session.execute(select(Job))).scalar_one()


async def chunks(sm: async_sessionmaker[AsyncSession]) -> list[tuple[int, str | None, str]]:
    async with sm() as session:
        rows = await session.execute(
            select(JobChunk.ord, JobChunk.section, JobChunk.content).order_by(JobChunk.ord)
        )
        return [tuple(row) for row in rows]


async def test_llm_outage_falls_back_to_heuristics_then_reextract_repairs(
    sessionmaker: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    await Indexer(sessionmaker, DownExtractor(), HashingEmbedder(EMBEDDING_DIM)).index(POSTING)

    job = await stored(sessionmaker)
    assert job.extraction_status == "fallback"
    assert (job.seniority, job.years_required_min) == ("senior", 5)
    assert job.required_skills == []

    monkeypatch.setattr(reextract, "get_llm", lambda: CompactJsonLLM())
    monkeypatch.setattr(reextract, "get_sessionmaker", lambda: sessionmaker)
    async with sessionmaker() as session:
        before = await cache_store.index_version(session)
    assert (await reextract.reextract(include_empty=False))[:2] == (1, 1)
    async with sessionmaker() as session:
        assert await cache_store.index_version(session) == (before or 0) + 1

    job = await stored(sessionmaker)
    assert job.extraction_status == "ok"
    assert job.required_skills == ["python", "postgresql"]
    *prose, profile = await chunks(sessionmaker)
    assert [section for _, section, _ in prose].count("profile") == 0
    assert profile[:2] == (len(prose), "profile")
    # The heuristic chunk had the location's city; the LLM found no office city.
    assert profile[2].splitlines() == [
        "Senior Python Developer — acme",
        "senior, hybrid",
        "python, postgresql",
    ]


class SpentLLM:
    caches_prompts = False

    def __init__(self) -> None:
        self.calls = 0

    async def complete_json(self, **_: Any) -> str:
        self.calls += 1
        raise BudgetExceeded("extraction", 24.0, 24.0)


async def test_reextract_stops_cleanly_once_the_budget_is_spent(
    sessionmaker: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexer = Indexer(sessionmaker, DownExtractor(), HashingEmbedder(EMBEDDING_DIM))
    await indexer.index(POSTING)
    await indexer.index(POSTING.model_copy(update={"external_id": "2", "url": "https://e.com/2"}))
    llm = SpentLLM()
    monkeypatch.setattr(reextract, "get_llm", lambda: llm)
    monkeypatch.setattr(reextract, "get_sessionmaker", lambda: sessionmaker)

    assert (await reextract.reextract(include_empty=False, retries_only=True))[:2] == (0, 2)
    assert llm.calls == 1


class FailsOnTitle:
    caches_prompts = False

    def __init__(self, bad_title: str) -> None:
        self.bad_title = bad_title
        self.titles: list[str] = []

    async def complete_json(self, *, user: str, **_: Any) -> str:
        title = user.splitlines()[0].removeprefix("Title: ")
        self.titles.append(title)
        if title == self.bad_title:
            raise LLMError("the model keeps timing out on this posting")
        return '{"sen": "senior", "req": ["python"]}'


class StopRounds(Exception):
    pass


async def test_rounds_move_past_jobs_that_keep_failing(
    sessionmaker: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexer = Indexer(sessionmaker, DownExtractor(), HashingEmbedder(EMBEDDING_DIM))
    await indexer.index(POSTING.model_copy(update={"title": "Broken"}))
    await indexer.index(POSTING.model_copy(update={"external_id": "2", "url": "https://e.com/2"}))
    llm = FailsOnTitle("Broken")
    monkeypatch.setattr(reextract, "get_llm", lambda: llm)
    monkeypatch.setattr(reextract, "get_sessionmaker", lambda: sessionmaker)
    rounds = 0

    async def sleep(_: float) -> None:
        nonlocal rounds
        rounds += 1
        if rounds == 4:
            raise StopRounds

    with pytest.raises(StopRounds):
        await reextract.every(3600, limit=1, sleep=sleep)

    # The broken job waits for its backoff instead of being retried in every round.
    assert llm.titles == ["Broken", POSTING.title]


async def test_manual_run_leaves_pending_jobs_to_the_batch_unless_asked(
    sessionmaker: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    indexer = Indexer(
        sessionmaker, DownExtractor(), HashingEmbedder(EMBEDDING_DIM), defer_extraction=True
    )
    await indexer.index(POSTING)
    monkeypatch.setattr(reextract, "get_llm", lambda: CompactJsonLLM())
    monkeypatch.setattr(reextract, "get_sessionmaker", lambda: sessionmaker)

    for widened in (False, True):
        assert (await reextract.reextract(widened, widened)).selected == 0
    assert (await reextract.reextract(False, include_pending=True))[:2] == (1, 1)


async def make_due(sm: async_sessionmaker[AsyncSession]) -> None:
    async with sm() as session, session.begin():
        await session.execute(text("UPDATE job SET extraction_retry_at = now() - interval '1s'"))


async def test_periodic_retries_stop_at_the_cap_but_a_manual_run_still_tries(
    sessionmaker: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    await Indexer(sessionmaker, DownExtractor(), HashingEmbedder(EMBEDDING_DIM)).index(POSTING)
    job = await stored(sessionmaker)
    assert (job.extraction_attempts, job.extraction_retry_at) == (1, None)
    llm = FailsOnTitle(POSTING.title)
    monkeypatch.setattr(reextract, "get_llm", lambda: llm)
    monkeypatch.setattr(reextract, "get_sessionmaker", lambda: sessionmaker)

    async def periodic() -> int:
        return (await reextract.reextract(False, retries_only=True)).selected

    assert await periodic() == 1
    job = await stored(sessionmaker)
    assert job.extraction_attempts == 2
    assert job.extraction_retry_at is not None
    assert await periodic() == 0

    await make_due(sessionmaker)
    assert await periodic() == 1
    await make_due(sessionmaker)
    assert await periodic() == 0
    assert (await stored(sessionmaker)).extraction_attempts == 3

    assert (await reextract.reextract(include_empty=False)).selected == 1
    assert len(llm.titles) == 3


FAILED = {"heuristic", "failed", "batch_failed", "waiting", "capped"}


def extraction(
    status: str,
    *,
    version: int | None = None,
    attempts: int = 0,
    retry_in: timedelta | None = None,
    skills: tuple[str, ...] = ("python",),
) -> dict[str, Any]:
    return {
        "extraction_status": status,
        "extraction_version": version,
        "extraction_attempts": attempts,
        "extraction_retry_at": None if retry_in is None else func.now() + retry_in,
        "required_skills": list(skills),
    }


STATES = {
    "current": extraction("ok", version=EXTRACTION_VERSION),
    "outdated": extraction("ok", version=EXTRACTION_VERSION - 1),
    "unversioned": extraction("ok"),
    "empty": extraction("ok", version=EXTRACTION_VERSION, skills=()),
    "heuristic": extraction("heuristic"),
    "pending": extraction("pending"),
    "failed": extraction("fallback", attempts=1),
    "batch_failed": extraction("batch_failed", attempts=2, retry_in=-timedelta(hours=1)),
    "waiting": extraction("fallback", attempts=1, retry_in=timedelta(hours=1)),
    "capped": extraction("fallback", attempts=3),
}


async def jobs_in_states(sm: async_sessionmaker[AsyncSession]) -> None:
    """One job per entry of STATES, its external id the entry's name."""
    indexer = Indexer(sm, DownExtractor(), HashingEmbedder(EMBEDDING_DIM))
    for name in STATES:
        url = f"https://example.com/{name}"
        await indexer.index(POSTING.model_copy(update={"external_id": name, "url": url}))
    async with sm() as session, session.begin():
        for name, columns in STATES.items():
            await session.execute(update(Job).where(Job.external_id == name).values(**columns))


async def selected(
    sm: async_sessionmaker[AsyncSession], condition: ColumnElement[bool]
) -> set[str]:
    async with sm() as session:
        return set((await session.scalars(select(Job.external_id).where(condition))).all())


@pytest.mark.parametrize(
    ("include_empty", "include_outdated", "expected"),
    [
        (False, False, FAILED),
        (True, False, FAILED | {"empty"}),
        (False, True, FAILED | {"outdated", "unversioned"}),
    ],
    ids=["failed", "empty", "outdated"],
)
async def test_manual_selection_takes_failed_extractions_and_on_request_empty_or_outdated_ones(
    sessionmaker: async_sessionmaker[AsyncSession],
    include_empty: bool,
    include_outdated: bool,
    expected: set[str],
) -> None:
    await jobs_in_states(sessionmaker)
    condition = reextract.selection(include_empty, include_outdated)
    assert await selected(sessionmaker, condition) == expected


async def test_retries_only_selects_failed_jobs_due_with_attempts_left(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await jobs_in_states(sessionmaker)
    condition = reextract.selection(False, False, retries_only=True, max_attempts=3)
    assert await selected(sessionmaker, condition) == {"failed", "batch_failed"}


FACTS = JobFacts(seniority="senior", remote_policy="hybrid", required_skills=["python"])


async def updated_events(sm: async_sessionmaker[AsyncSession]) -> int:
    count = select(func.count()).select_from(Outbox).where(Outbox.topic == "job.updated")
    async with sm() as session:
        return (await session.execute(count)).scalar_one()


async def fallback_job(
    sm: async_sessionmaker[AsyncSession],
) -> tuple[Job, list[tuple[int, str | None, str]]]:
    """A job indexed with heuristic facts, and its chunks without the profile chunk."""
    await Indexer(sm, DownExtractor(), HashingEmbedder(EMBEDDING_DIM)).index(POSTING)
    every = await chunks(sm)
    prose = [chunk for chunk in every if chunk[1] != "profile"]
    assert len(prose) == len(every) - 1
    return await stored(sm), prose


async def test_written_facts_replace_the_profile_chunk_as_the_last_one(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    job, prose = await fallback_job(sessionmaker)
    embedder = HashingEmbedder(EMBEDDING_DIM)
    profile = await embed_profile(embedder, job.title, job.company, FACTS)

    async with sessionmaker() as session, session.begin():
        assert await write_llm_facts(session, job.id, job.content_hash, FACTS, profile)

    *kept, last = await chunks(sessionmaker)
    assert kept == prose
    assert last == (len(prose), "profile", profile.content)
    distance = select(JobChunk.embedding.cosine_distance(profile.embedding)).where(
        JobChunk.section == "profile"
    )
    async with sessionmaker() as session:
        assert (await session.execute(distance)).scalar_one() == pytest.approx(0, abs=1e-6)
    job = await stored(sessionmaker)
    assert (job.extraction_status, job.required_skills) == ("ok", ["python"])
    assert await updated_events(sessionmaker) == 1


async def test_facts_without_a_profile_drop_the_old_profile_chunk(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    job, prose = await fallback_job(sessionmaker)
    profile = await embed_profile(
        HashingEmbedder(EMBEDDING_DIM), job.title, job.company, JobFacts()
    )

    async with sessionmaker() as session, session.begin():
        assert await write_llm_facts(session, job.id, job.content_hash, JobFacts(), profile)

    assert await chunks(sessionmaker) == prose
    assert (await stored(sessionmaker)).extraction_status == "ok"
    assert await updated_events(sessionmaker) == 1


@pytest.mark.parametrize("changed", ["content", "company"])
async def test_facts_for_a_job_changed_since_it_was_read_write_nothing(
    sessionmaker: async_sessionmaker[AsyncSession], changed: str
) -> None:
    await Indexer(sessionmaker, DownExtractor(), HashingEmbedder(EMBEDDING_DIM)).index(POSTING)
    job, before = await stored(sessionmaker), await chunks(sessionmaker)
    digest = b"older content" if changed == "content" else job.content_hash
    company = "Acme Holding" if changed == "company" else job.company
    profile = await embed_profile(HashingEmbedder(EMBEDDING_DIM), job.title, company, FACTS)

    async with sessionmaker() as session, session.begin():
        assert not await write_llm_facts(session, job.id, digest, FACTS, profile)

    assert await chunks(sessionmaker) == before
    assert (await stored(sessionmaker)).extraction_status == "fallback"
    assert await updated_events(sessionmaker) == 0
