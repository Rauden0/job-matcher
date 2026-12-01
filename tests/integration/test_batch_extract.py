import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import BatchResults, succeeded
from prometheus_client import REGISTRY
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.budget.guard import BudgetGuard, BudgetPolicy
from jobmatcher.budget.ledger import UsageLedger
from jobmatcher.budget.pricing import TokenUsage
from jobmatcher.db import cache_store
from jobmatcher.db.models import EMBEDDING_DIM, Job, JobChunk, Outbox
from jobmatcher.domain import RawPosting
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.batch_extract import BatchExtraction
from jobmatcher.ingest.indexer import Indexer
from jobmatcher.search.embeddings import HashingEmbedder

GOOD = (
    '{"sen": "senior", "yrs": 5, "rem": null, "city": null, "smin": null, "smax": null,'
    ' "cur": null, "ct": null, "tech": ["go"], "req": ["go"], "nice": [], "lang": []}'
)


@dataclass
class FakeBatches:
    requests: list[dict[str, Any]] = field(default_factory=list)
    polls: int = 0
    created: int = 0
    before_results: Callable[[], Awaitable[None]] | None = None

    async def create(self, requests: list[dict[str, Any]]) -> SimpleNamespace:
        self.requests = requests
        self.created += 1
        return SimpleNamespace(id="batch_1")

    async def retrieve(self, batch_id: str) -> SimpleNamespace:
        self.polls += 1
        return SimpleNamespace(processing_status="ended" if self.polls > 1 else "in_progress")

    async def results(self, batch_id: str) -> BatchResults:
        if self.before_results is not None:
            await self.before_results()
        first, second = (r["custom_id"] for r in self.requests)
        return BatchResults([succeeded(first, GOOD), succeeded(second, "not json")])


def posting(external_id: str, description: str = "<p>Go</p>") -> RawPosting:
    return RawPosting(
        kind="greenhouse",
        company="acme",
        external_id=external_id,
        url=f"https://example.com/{external_id}",
        title=f"Go Developer {external_id}",
        location="Brno",
        description_html=description,
    )


def deferred_indexer(sessionmaker: async_sessionmaker[AsyncSession]) -> Indexer:
    return Indexer(
        sessionmaker, HeuristicExtractor(), HashingEmbedder(EMBEDDING_DIM), defer_extraction=True
    )


def extraction_with(
    sessionmaker: async_sessionmaker[AsyncSession], batches: FakeBatches, budget: float = 40.0
) -> BatchExtraction:
    ledger = UsageLedger(sessionmaker)
    return BatchExtraction(
        SimpleNamespace(messages=SimpleNamespace(batches=batches)),
        sessionmaker,
        ledger,
        BudgetGuard(ledger, BudgetPolicy(budget, extraction_share=1.0)),
        "claude-haiku-5-5",
        poll_interval_s=0,
        max_poll_failures=30,
        embedder=HashingEmbedder(EMBEDDING_DIM),
    )


async def version(sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    async with sessionmaker() as session:
        found = await cache_store.index_version(session)
    assert found is not None
    return found


async def statuses(sessionmaker: async_sessionmaker[AsyncSession]) -> list[tuple[Any, ...]]:
    async with sessionmaker() as session:
        rows = await session.execute(
            select(Job.extraction_status, Job.seniority, Job.description).order_by(Job.id)
        )
        return [tuple(r) for r in rows]


async def test_batch_extracts_pending_jobs_and_records_usage(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async with sessionmaker() as session, session.begin():
        await session.execute(text("TRUNCATE llm_usage"))
    for external_id in ("1", "2"):
        await deferred_indexer(sessionmaker).index(posting(external_id))
    batches = FakeBatches()
    extraction = extraction_with(sessionmaker, batches)
    before = await version(sessionmaker)

    assert await extraction.run() == (1, 2)
    assert await version(sessionmaker) == before + 1

    async with sessionmaker() as session:
        updated = await session.execute(
            select(Outbox.payload["external_id"].astext).where(Outbox.topic == "job.updated")
        )
        assert updated.scalars().all() == ["1"]
        batch_rows = (
            await session.execute(text("SELECT count(*) FROM llm_usage WHERE batch"))
        ).scalar_one()
    assert [r[:2] for r in await statuses(sessionmaker)] == [
        ("ok", "senior"),
        ("batch_failed", None),
    ]
    assert batch_rows == 2
    assert batches.requests[0]["params"]["output_config"]["format"]["type"] == "json_schema"


@dataclass
class StoppedWhilePolling(FakeBatches):
    """The process is stopped (a deploy, an OOM kill) while the batch is processing."""

    polling: asyncio.Event = field(default_factory=asyncio.Event)

    async def retrieve(self, batch_id: str) -> SimpleNamespace:
        self.polling.set()
        await asyncio.Event().wait()
        raise AssertionError("never woken")


async def test_restarted_extraction_resumes_its_batch_instead_of_paying_again(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async with sessionmaker() as session, session.begin():
        await session.execute(text("TRUNCATE llm_usage"))
    for external_id in ("1", "2"):
        await deferred_indexer(sessionmaker).index(posting(external_id))
    stopped = StoppedWhilePolling()
    first = asyncio.create_task(extraction_with(sessionmaker, stopped).run())
    await stopped.polling.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert await extraction_with(sessionmaker, FakeBatches()).pending_jobs(10) == []

    resumed = FakeBatches(requests=stopped.requests)
    assert await extraction_with(sessionmaker, resumed).run() == (1, 2)

    assert resumed.created == 0
    assert [r[:2] for r in await statuses(sessionmaker)] == [
        ("ok", "senior"),
        ("batch_failed", None),
    ]
    async with sessionmaker() as session:
        left = (await session.execute(text("SELECT count(*) FROM extraction_batch_job"))).one()
        usage = (await session.execute(text("SELECT count(*) FROM llm_usage WHERE batch"))).one()
    assert (left[0], usage[0]) == (0, 2)


async def profile_chunks(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> dict[int, tuple[int, str, str | None]]:
    """Per job: its profile chunk's ord, content and embedding model, and its last ord."""
    async with sessionmaker() as session:
        rows = (
            await session.execute(
                select(
                    JobChunk.job_id,
                    JobChunk.ord,
                    JobChunk.content,
                    JobChunk.embedding_model,
                ).where(JobChunk.section == "profile")
            )
        ).all()
    return {job_id: (ord, content, model) for job_id, ord, content, model in rows}


async def test_batch_facts_rebuild_the_profile_chunk(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    for external_id in ("1", "2"):
        await deferred_indexer(sessionmaker).index(posting(external_id))
    before = await profile_chunks(sessionmaker)

    await extraction_with(sessionmaker, FakeBatches()).run()

    after = await profile_chunks(sessionmaker)
    first, second = sorted(after)
    assert "senior" not in before[first][1]
    assert after[first][0] == before[first][0]
    assert after[first][1].splitlines() == ["Go Developer 1 — acme", "senior", "go"]
    assert after[first][2] == f"hashing-{EMBEDDING_DIM}"
    assert after[second] == before[second]
    async with sessionmaker() as session:
        counts = await session.execute(
            text("SELECT job_id, count(*) FROM job_chunk WHERE section = 'profile' GROUP BY 1")
        )
        assert sorted(c for _, c in counts) == [1, 1]


async def test_failed_batch_jobs_are_not_resubmitted_before_their_retry_time(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    for external_id in ("1", "2"):
        await deferred_indexer(sessionmaker).index(posting(external_id))
    batches = FakeBatches()
    extraction = extraction_with(sessionmaker, batches)
    await extraction.run()

    assert await extraction.run() == (0, 0)
    assert batches.created == 1


async def test_job_changed_during_batch_keeps_newer_content(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = deferred_indexer(sessionmaker)
    for external_id in ("1", "2"):
        await indexer.index(posting(external_id))

    async def reindex_first() -> None:
        await indexer.index(posting("1", "<p>Rust now</p>"))

    batches = FakeBatches(before_results=reindex_first)

    assert await extraction_with(sessionmaker, batches).run() == (0, 2)
    rows = await statuses(sessionmaker)
    assert rows[0] == ("pending", None, "Rust now")
    assert rows[1][0] == "batch_failed"


async def test_batch_is_trimmed_to_the_jobs_the_remaining_budget_pays_for(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async with sessionmaker() as session, session.begin():
        await session.execute(text("TRUNCATE llm_usage"))
    ledger = UsageLedger(sessionmaker)
    per_job = await ledger.record(
        purpose="extraction",
        model="claude-haiku-5-5",
        usage=TokenUsage(800_000, 60_000),
        batch=True,
    )
    for external_id in ("1", "2", "3"):
        await deferred_indexer(sessionmaker).index(posting(external_id))
    batches = FakeBatches()

    await extraction_with(sessionmaker, batches, budget=per_job * 3.5).run()

    assert len(batches.requests) == 2


@dataclass
class FailingBatches(FakeBatches):
    async def retrieve(self, batch_id: str) -> SimpleNamespace:
        return SimpleNamespace(processing_status="ended")

    async def results(self, batch_id: str) -> BatchResults:
        return BatchResults([succeeded(r["custom_id"], "not json") for r in self.requests])


async def make_due(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    async with sessionmaker() as session, session.begin():
        await session.execute(text("UPDATE job SET extraction_retry_at = now() - interval '1s'"))


async def retry_state(sessionmaker: async_sessionmaker[AsyncSession]) -> tuple[Any, ...]:
    async with sessionmaker() as session:
        row = await session.execute(
            text(
                "SELECT extraction_status, extraction_attempts,"
                " round(extract(epoch FROM extraction_retry_at - now()) / 3600)"
                " FROM job ORDER BY id LIMIT 1"
            )
        )
        return tuple(row.one())


def exhausted() -> float:
    return REGISTRY.get_sample_value("jobmatcher_extraction_retries_exhausted_total") or 0.0


async def test_failed_batch_jobs_are_retried_with_backoff_until_the_cap(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await deferred_indexer(sessionmaker).index(posting("1"))
    batches = FailingBatches()
    extraction = extraction_with(sessionmaker, batches)
    before = exhausted()

    assert await extraction.run() == (0, 1)
    assert await retry_state(sessionmaker) == ("batch_failed", 1, 1)
    assert await extraction.run() == (0, 0)

    await make_due(sessionmaker)
    assert await extraction.run() == (0, 1)
    assert await retry_state(sessionmaker) == ("batch_failed", 2, 6)

    await make_due(sessionmaker)
    assert await extraction.run() == (0, 1)
    assert await retry_state(sessionmaker) == ("batch_failed", 3, 24)
    assert exhausted() == before + 1

    await make_due(sessionmaker)
    assert await extraction.run() == (0, 0)
    assert batches.created == 3


async def test_new_content_resets_the_retry_count(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = deferred_indexer(sessionmaker)
    await indexer.index(posting("1"))
    async with sessionmaker() as session, session.begin():
        await session.execute(
            text("UPDATE job SET extraction_status = 'batch_failed', extraction_attempts = 3")
        )

    await indexer.index(posting("1", "<p>Rust now</p>"))

    assert await retry_state(sessionmaker) == ("pending", 0, None)
    assert await extraction_with(sessionmaker, FailingBatches()).run() == (0, 1)
