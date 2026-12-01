import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.config import get_settings
from jobmatcher.db import cache_store, repository
from jobmatcher.db.models import EMBEDDING_DIM, Job, JobListing, ListingScope, Outbox
from jobmatcher.domain import JobFacts, RawPosting
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.indexer import Indexer
from jobmatcher.ingest.listing_sync import sync_listing
from jobmatcher.search.embeddings import HashingEmbedder

pytestmark = pytest.mark.integration

# Relative to now: a scope's ids older than JOB_MAX_UNSEEN_DAYS stop counting.
T0 = datetime.now(UTC).replace(microsecond=0) - timedelta(days=1)


def at(hours: int) -> datetime:
    return T0 + timedelta(hours=hours)


def posting(external_id: str, crawled_at: datetime | None = None) -> RawPosting:
    return RawPosting(
        kind="greenhouse",
        company="acme",
        external_id=external_id,
        url=f"https://example.com/{external_id}",
        title="Python Developer",
        location="Brno",
        description_html="<p>Python</p>",
        crawled_at=crawled_at,
    )


def event(
    ids: list[str],
    complete: bool = True,
    *,
    scope: str | None = None,
    crawled_at: datetime | None = None,
) -> bytes:
    body: dict[str, object] = {
        "kind": "greenhouse",
        "source": "acme",
        "external_ids": ids,
        "complete": complete,
    }
    if scope is not None:
        body["scope"] = scope
    if crawled_at is not None:
        body["crawled_at"] = crawled_at.isoformat()
    return json.dumps(body).encode()


async def index(
    sm: async_sessionmaker[AsyncSession], *ids: str, crawled_at: datetime | None = None
) -> None:
    indexer = Indexer(sm, HeuristicExtractor(), HashingEmbedder(EMBEDDING_DIM))
    for external_id in ids:
        await indexer.index(posting(external_id, crawled_at))


async def statuses(sm: async_sessionmaker[AsyncSession]) -> dict[str, str]:
    async with sm() as session:
        rows = await session.execute(select(Job.external_id, Job.status))
        return {external_id: status for external_id, status in rows}


async def listed_by(sm: async_sessionmaker[AsyncSession]) -> dict[str, set[str]]:
    scopes: dict[str, set[str]] = {}
    async with sm() as session:
        for scope, external_id in await session.execute(
            select(JobListing.scope, JobListing.external_id)
        ):
            scopes.setdefault(scope, set()).add(external_id)
    return scopes


async def test_complete_listing_closes_missing_jobs(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1", "2")

    result = await sync_listing(sessionmaker, event(["1"]))

    assert result is not None and result.closed == 1
    assert await statuses(sessionmaker) == {"1": "open", "2": "closed"}
    async with sessionmaker() as session:
        topics = (await session.execute(select(Outbox.topic))).scalars().all()
    assert "job.closed" in topics


async def test_incomplete_listing_never_closes(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1", "2")

    await sync_listing(sessionmaker, event(["1"], complete=False))

    assert await statuses(sessionmaker) == {"1": "open", "2": "open"}


async def test_empty_listing_never_closes(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    await index(sessionmaker, "1")

    await sync_listing(sessionmaker, event([]))

    assert await statuses(sessionmaker) == {"1": "open"}


async def test_listed_closed_job_is_reopened(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1", "2")
    await sync_listing(sessionmaker, event(["1"]))

    result = await sync_listing(sessionmaker, event(["1", "2"]))

    assert result is not None and result.reopened == 1
    assert await statuses(sessionmaker) == {"1": "open", "2": "open"}


async def test_jobs_unseen_for_too_long_are_closed(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "old", "fresh")
    async with sessionmaker() as session, session.begin():
        await session.execute(
            update(Job)
            .where(Job.external_id == "old")
            .values(last_seen_at=func.now() - timedelta(days=8))
        )

    async with sessionmaker() as session:
        version = await cache_store.index_version(session)

    async with sessionmaker() as session, session.begin():
        closed = await repository.close_stale_jobs(session, timedelta(days=7))

    assert closed == 1
    assert await statuses(sessionmaker) == {"old": "closed", "fresh": "open"}
    async with sessionmaker() as session:
        topics = (await session.execute(select(Outbox.topic))).scalars().all()
        assert await cache_store.index_version(session) > version
    assert topics.count("job.closed") == 1


async def test_stale_job_reopens_when_listed_again(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1")
    async with sessionmaker() as session, session.begin():
        await session.execute(update(Job).values(last_seen_at=func.now() - timedelta(days=8)))
        await repository.close_stale_jobs(session, timedelta(days=7))

    await sync_listing(sessionmaker, event(["1"], complete=False))

    assert await statuses(sessionmaker) == {"1": "open"}


async def test_listing_larger_than_bind_param_limit_is_synced(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1", "2")
    listed = ["1", *(f"x{i}" for i in range(40_000))]

    result = await sync_listing(sessionmaker, event(listed))

    assert result is not None and result.closed == 1
    assert await statuses(sessionmaker) == {"1": "open", "2": "closed"}


async def test_open_listing_sync_does_not_block_the_source_lookup(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async with sessionmaker() as setup, setup.begin():
        created = await repository.get_or_create_source(setup, "greenhouse", "acme")
    async with sessionmaker() as long_sync, long_sync.begin():
        assert await repository.get_or_create_source(long_sync, "greenhouse", "acme") == created
        async with sessionmaker() as other, other.begin():
            await other.execute(text("SET LOCAL lock_timeout = '1s'"))
            assert await repository.get_or_create_source(other, "greenhouse", "acme") == created


async def test_complete_listing_of_one_scope_spares_jobs_another_scope_lists(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "a1", "a2", "b1", crawled_at=T0)
    await sync_listing(sessionmaker, event(["b1"], False, scope="search-b", crawled_at=at(1)))

    first = await sync_listing(
        sessionmaker, event(["a1", "a2"], scope="search-a", crawled_at=at(2))
    )
    second = await sync_listing(sessionmaker, event(["a1"], scope="search-a", crawled_at=at(3)))

    assert first is not None and first.closed == 0
    assert second is not None and second.closed == 1
    assert await statuses(sessionmaker) == {"a1": "open", "a2": "closed", "b1": "open"}
    assert await listed_by(sessionmaker) == {"search-a": {"a1"}, "search-b": {"b1"}}


async def test_job_two_scopes_list_closes_when_both_drop_it(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "shared", "a", "b", crawled_at=T0)
    await sync_listing(
        sessionmaker, event(["shared", "a"], False, scope="search-a", crawled_at=at(1))
    )
    await sync_listing(
        sessionmaker, event(["shared", "b"], False, scope="search-b", crawled_at=at(1))
    )

    dropped_by_a = await sync_listing(
        sessionmaker, event(["a"], scope="search-a", crawled_at=at(2))
    )
    assert dropped_by_a is not None and dropped_by_a.closed == 0
    dropped_by_b = await sync_listing(
        sessionmaker, event(["b"], scope="search-b", crawled_at=at(3))
    )

    assert dropped_by_b is not None and dropped_by_b.closed == 1
    assert await statuses(sessionmaker) == {"shared": "closed", "a": "open", "b": "open"}


async def test_listing_advances_the_crawl_time_of_the_jobs_it_reopens_and_sees(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1", "2", crawled_at=T0)
    await sync_listing(sessionmaker, event(["1"], crawled_at=at(1)))

    await sync_listing(sessionmaker, event(["1", "2"], crawled_at=at(3)))

    async with sessionmaker() as session:
        crawled = dict((await session.execute(select(Job.external_id, Job.crawled_at))).all())
    assert crawled == {"1": at(3), "2": at(3)}


async def test_listing_crawled_before_the_scopes_last_one_is_ignored(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1", "2", crawled_at=T0)
    await sync_listing(sessionmaker, event(["1"], scope="search-a", crawled_at=at(2)))

    stale = await sync_listing(sessionmaker, event(["1", "2"], scope="search-a", crawled_at=at(1)))
    redelivered = await sync_listing(sessionmaker, event(["1"], scope="search-a", crawled_at=at(2)))
    other_scope = await sync_listing(
        sessionmaker, event(["2"], False, scope="search-b", crawled_at=at(1))
    )

    assert stale is not None and stale.stale and (stale.reopened, stale.closed) == (0, 0)
    assert redelivered is not None and not redelivered.stale
    assert other_scope is not None and not other_scope.stale
    assert await statuses(sessionmaker) == {"1": "open", "2": "closed"}
    assert await listed_by(sessionmaker) == {"search-a": {"1"}, "search-b": {"2"}}
    async with sessionmaker() as session:
        stored = dict(
            (await session.execute(select(ListingScope.scope, ListingScope.crawled_at))).all()
        )
    assert stored == {"search-a": at(2), "search-b": at(1)}


async def test_listing_without_a_scope_is_scoped_to_its_source(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1", "2", "3", crawled_at=T0)
    await sync_listing(sessionmaker, event(["1", "2"], False, crawled_at=at(2)))

    stale = await sync_listing(sessionmaker, event(["1"], scope="acme", crawled_at=at(1)))
    result = await sync_listing(sessionmaker, event(["1"], scope="acme", crawled_at=at(3)))

    assert stale is not None and stale.stale
    assert result is not None and result.closed == 2
    assert await statuses(sessionmaker) == {"1": "open", "2": "closed", "3": "closed"}
    assert await listed_by(sessionmaker) == {"acme": {"1"}}


async def test_listing_may_arrive_before_the_posting_it_lists(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "a1", crawled_at=T0)
    await sync_listing(sessionmaker, event(["b1"], False, scope="search-b", crawled_at=at(1)))
    await index(sessionmaker, "b1", crawled_at=T0)

    result = await sync_listing(sessionmaker, event(["a1"], scope="search-a", crawled_at=at(2)))

    assert result is not None and result.closed == 0
    assert await statuses(sessionmaker) == {"a1": "open", "b1": "open"}


async def test_ids_a_scope_stopped_listing_long_ago_keep_no_job_open(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await index(sessionmaker, "1", "2", crawled_at=T0)
    await sync_listing(sessionmaker, event(["1", "2"], False, scope="removed", crawled_at=at(1)))
    lapsed = timedelta(days=get_settings().job_max_unseen_days + 1)
    async with sessionmaker() as session, session.begin():
        await session.execute(update(JobListing).values(last_listed_at=func.now() - lapsed))

    result = await sync_listing(sessionmaker, event(["1"], scope="search-a", crawled_at=at(2)))

    assert result is not None and result.closed == 1
    assert await statuses(sessionmaker) == {"1": "open", "2": "closed"}
    assert await listed_by(sessionmaker) == {"search-a": {"1"}}


async def test_listings_of_a_source_wait_for_each_other_but_postings_do_not(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async with sessionmaker() as setup, setup.begin():
        source_id = await repository.get_or_create_source(setup, "greenhouse", "acme")
    record = repository.PostingRecord("greenhouse", "acme", "1", "u", "t", None, "d", b"x")

    async with sessionmaker() as listing, listing.begin():
        await repository.sync_listing(listing, source_id, {"x"}, False, scope="search-a")
        async with sessionmaker() as posting_tx, posting_tx.begin():
            await posting_tx.execute(text("SET LOCAL lock_timeout = '1s'"))
            job_id = await repository.upsert_job(
                posting_tx, source_id, record, JobFacts(), "ok", [], []
            )
        with pytest.raises(DBAPIError):
            async with sessionmaker() as other, other.begin():
                await other.execute(text("SET LOCAL lock_timeout = '200ms'"))
                await repository.sync_listing(other, source_id, {"y"}, False, scope="search-b")

    assert job_id is not None
