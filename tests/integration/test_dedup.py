import asyncio
import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.db import cache_store, repository
from jobmatcher.db.models import EMBEDDING_DIM, Job, Outbox
from jobmatcher.domain import RawPosting
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.indexer import Indexer
from jobmatcher.search.embeddings import HashingEmbedder

pytestmark = pytest.mark.integration

FULL = "<p>" + "Python data collection and MES integration for our plant. " * 12 + "</p>"
OTHER_FULL = "<p>" + "Kotlin mobile apps, payments and a design system to own. " * 12 + "</p>"
STUB = "<p>Python Developer</p>"
T0 = datetime(2026, 11, 1, 8, tzinfo=UTC)


def posting(
    kind: str,
    external_id: str,
    body: str,
    *,
    company: str = "Acme",
    title: str = "Python Developer",
    crawled_at: datetime | None = None,
    url: str | None = None,
) -> RawPosting:
    return RawPosting(
        kind=kind,
        company=company,
        external_id=external_id,
        # Each source links to its own site, as boards and ATSes do.
        url=url or f"https://{kind}.example.com/{external_id}",
        title=title,
        location="Brno",
        description_html=body,
        crawled_at=crawled_at,
    )


def make_indexer(sm: async_sessionmaker[AsyncSession]) -> Indexer:
    return Indexer(sm, HeuristicExtractor(), HashingEmbedder(EMBEDDING_DIM))


async def canonicals(sm: async_sessionmaker[AsyncSession]) -> dict[str, str | None]:
    names = await _ids(sm)
    async with sm() as session:
        rows = await session.execute(select(Job.external_id, Job.canonical_job_id))
        return {external_id: names[c] if c else None for external_id, c in rows}


async def _ids(sm: async_sessionmaker[AsyncSession]) -> dict[int, str]:
    async with sm() as session:
        return dict((await session.execute(select(Job.id, Job.external_id))).all())


async def sync(
    sm: async_sessionmaker[AsyncSession],
    kind: str,
    listed: set[str],
    listed_at: datetime | None = None,
) -> repository.ListingSync:
    async with sm() as session, session.begin():
        source_id = await repository.get_or_create_source(session, kind, "Acme")
        return await repository.sync_listing(
            session, source_id, listed, True, listed_at, scope="Acme"
        )


async def topics(sm: async_sessionmaker[AsyncSession]) -> list[str]:
    async with sm() as session:
        return list((await session.execute(select(Outbox.topic).order_by(Outbox.id))).scalars())


async def test_thin_stub_is_hidden_behind_the_full_copy(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stub", STUB))
    await indexer.index(posting("workday", "full", FULL))

    assert await canonicals(sessionmaker) == {"stub": "full", "full": None}


async def test_a_copy_without_accents_in_title_is_hidden(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("workday", "full", FULL, title="Účetní"))
    await indexer.index(posting("jobscz", "stub", STUB, title="Ucetni"))

    assert await canonicals(sessionmaker) == {"stub": "full", "full": None}


async def test_names_without_latin_letters_do_not_all_agree(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("workday", "full", FULL, company="Яндекс"))
    await indexer.index(posting("jobscz", "other", STUB, company="Газпром"))
    await indexer.index(posting("startupjobs", "same", STUB, company="Яндекс"))

    assert await canonicals(sessionmaker) == {"full": None, "other": None, "same": "full"}


async def test_cross_source_full_copy_needs_similar_text(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("workday", "full", FULL))
    await indexer.index(posting("jobscz", "copy", FULL.replace("</p>", " Apply.</p>")))
    await indexer.index(posting("lever", "different", OTHER_FULL))

    assert await canonicals(sessionmaker) == {"copy": "full", "full": None, "different": None}


async def test_padded_board_copy_does_not_hide_the_employers_own_posting(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    padded = FULL.replace("</p>", " Apply today, great pay, start at once.</p>")
    await indexer.index(posting("jobscz", "padded", padded))
    await indexer.index(posting("workday", "own", FULL))

    assert await canonicals(sessionmaker) == {"padded": "own", "own": None}


async def test_first_seen_board_posting_stays_canonical_over_a_later_fuller_copy(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "first", FULL))
    await indexer.index(posting("remoteok", "later", FULL.replace("</p>", " Apply.</p>")))

    assert await canonicals(sessionmaker) == {"first": None, "later": "first"}


async def test_copy_under_a_lookalike_company_name_hides_nothing(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    scam = FULL.replace("</p>", " Apply.</p>")
    await indexer.index(posting("remoteok", "scam", scam, company="Skoda Auto Recruiting"))
    await indexer.index(posting("jobscz", "genuine", FULL, company="Škoda Auto a.s."))

    assert await canonicals(sessionmaker) == {"scam": None, "genuine": None}


async def test_copies_linking_to_the_same_site_are_one_employers(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    first = posting("jobscz", "a", FULL, company="Acme Corp", url="https://www.careers.acme.com/1")
    later = posting(
        "remoteok", "b", FULL, company="Acme Corporation", url="https://careers.acme.com/jobs/2"
    )
    await indexer.index(first)
    await indexer.index(later)

    assert await canonicals(sessionmaker) == {"a": None, "b": "a"}


async def test_board_stub_with_the_legal_name_hides_behind_the_employers_slug(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stub", STUB, company="Thermo Fisher Scientific s.r.o."))
    await indexer.index(posting("greenhouse", "full", FULL, company="thermofisher"))

    assert await canonicals(sessionmaker) == {"stub": "full", "full": None}


async def test_same_source_full_copies_are_both_kept(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("workday", "a", FULL))
    await indexer.index(posting("workday", "b", FULL))

    assert await canonicals(sessionmaker) == {"a": None, "b": None}


async def test_title_change_moves_the_job_out_of_its_group(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stub", STUB))
    await indexer.index(posting("workday", "full", FULL))

    await indexer.index(posting("workday", "full", FULL, title="Senior Python Developer"))

    assert await canonicals(sessionmaker) == {"stub": None, "full": None}


async def test_stub_is_hidden_again_when_its_full_copy_is_rediscovered(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stub", STUB))
    await indexer.index(posting("workday", "full", FULL))
    await sync(sessionmaker, "workday", {"other"})
    assert await canonicals(sessionmaker) == {"stub": None, "full": None}

    await indexer.index(posting("workday", "full", FULL))

    assert await canonicals(sessionmaker) == {"stub": "full", "full": None}
    assert (await topics(sessionmaker))[-2:] == ["job.closed", "job.updated"]


async def test_listing_reopen_regroups_and_announces_the_job(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stub", STUB))
    await indexer.index(posting("workday", "full", FULL))
    await sync(sessionmaker, "workday", {"other"})

    result = await sync(sessionmaker, "workday", {"full"})

    assert result.reopened == 1
    assert await canonicals(sessionmaker) == {"stub": "full", "full": None}
    async with sessionmaker() as session:
        last = (await session.execute(select(Outbox).order_by(Outbox.id.desc()))).scalars().first()
    assert last is not None and last.topic == "job.updated"
    assert last.payload == {
        "job_id": (await _ids_by_external(sessionmaker))["full"],
        "kind": "workday",
        "source": "Acme",
        "external_id": "full",
        "url": "https://workday.example.com/full",
    }


async def _ids_by_external(sm: async_sessionmaker[AsyncSession]) -> dict[str, int]:
    return {external_id: job_id for job_id, external_id in (await _ids(sm)).items()}


async def test_stale_listing_does_not_reopen_a_job_a_newer_listing_closed(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await make_indexer(sessionmaker).index(posting("workday", "x", FULL, crawled_at=T0))
    await sync(sessionmaker, "workday", {"other"}, T0 + timedelta(hours=2))

    result = await sync(sessionmaker, "workday", {"x"}, T0 + timedelta(hours=1))

    assert result.reopened == 0
    async with sessionmaker() as session:
        assert (await session.execute(select(Job.status))).scalar_one() == "closed"


async def test_older_posting_does_not_reopen_a_job_a_newer_listing_closed(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("workday", "x", FULL, crawled_at=T0))
    await sync(sessionmaker, "workday", {"other"}, T0 + timedelta(hours=2))

    await indexer.index(posting("workday", "x", FULL, crawled_at=T0 + timedelta(hours=1)))

    async with sessionmaker() as session:
        assert (await session.execute(select(Job.status))).scalar_one() == "closed"


async def test_pointer_into_another_group_is_released(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stray", STUB, title="Go Developer"))
    await indexer.index(posting("workday", "full", FULL))
    ids = await _ids_by_external(sessionmaker)
    async with sessionmaker() as session, session.begin():
        await session.execute(
            text("UPDATE job SET canonical_job_id = :c WHERE id = :s"),
            {"c": ids["full"], "s": ids["stray"]},
        )

    await indexer.index(posting("workday", "full", FULL.replace("plant", "factory")))

    assert await canonicals(sessionmaker) == {"stray": None, "full": None}


async def test_concurrent_writers_of_one_group_neither_deadlock_nor_lose_the_grouping(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    for n in range(5):
        await indexer.index(posting(f"board{n}", "stub", STUB))
    await indexer.index(posting("workday", "full", FULL))

    for round_ in range(3):
        body = FULL.replace("plant", f"plant {round_}")
        await asyncio.gather(
            indexer.index(posting("workday", "full", body)),
            *(
                indexer.index(posting(f"board{n}", "stub", STUB + f"<p>{round_}</p>"))
                for n in range(5)
            ),
            sync(sessionmaker, "board0", {"stub"}),
        )

    async with sessionmaker() as session:
        rows = (await session.execute(select(Job.source_id, Job.canonical_job_id))).all()
    full_id = (await _ids_by_external(sessionmaker))["full"]
    assert sorted(c or 0 for _, c in rows) == [0] + [full_id] * 5


async def test_bulk_close_takes_a_bounded_number_of_advisory_locks(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    groups = repository.GROUP_LOCK_BUCKETS * 2
    async with sessionmaker() as session, session.begin():
        source_id = await repository.get_or_create_source(session, "jobscz", "board")
        await session.execute(
            text(
                """
                INSERT INTO job (source_id, external_id, url, title, company, description,
                                 content_hash)
                SELECT :source, g::text, 'u', 'Job ' || g, 'Acme', 'd', '\\x00'
                FROM generate_series(1, :n) g
                """
            ),
            {"source": source_id, "n": groups},
        )

    async with sessionmaker() as session, session.begin():
        closed = await repository.close_unlisted_jobs(session, source_id)
        held = (
            await session.execute(
                text(
                    "SELECT count(*) FROM pg_locks"
                    " WHERE locktype = 'advisory' AND pid = pg_backend_pid()"
                )
            )
        ).scalar_one()

    assert closed == groups
    assert 0 < held <= repository.GROUP_LOCK_BUCKETS


async def test_accented_company_names_share_a_group(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stub", STUB, company="Škoda Auto"))
    await indexer.index(posting("workday", "full", FULL, company="Skoda Auto a.s."))

    assert await canonicals(sessionmaker) == {"stub": "full", "full": None}


async def test_stub_of_another_company_with_the_same_key_prefix_stays(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stub", STUB, company="Sigma Solutions"))
    await indexer.index(posting("workday", "full", FULL, company="Sigma Software"))

    assert await canonicals(sessionmaker) == {"stub": None, "full": None}


def _migration(name: str) -> ModuleType:
    path = Path(__file__).parents[2] / "alembic" / "versions" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def test_migration_backfill_matches_the_ingest_rule(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    indexer = make_indexer(sessionmaker)
    await indexer.index(posting("jobscz", "stub", STUB))
    await indexer.index(posting("lever", "sigma-stub", STUB, company="Sigma Solutions"))
    await indexer.index(posting("workday", "sigma-full", FULL, company="Sigma Software"))
    await indexer.index(posting("workday", "full", FULL))
    await indexer.index(posting("lever", "copy", FULL.replace("</p>", " x</p>")))
    await indexer.index(posting("greenhouse", "different", OTHER_FULL))
    expected = await canonicals(sessionmaker)
    assert (expected["stub"], expected["copy"], expected["full"]) == ("full", "full", None)
    assert (expected["sigma-stub"], expected["sigma-full"]) == (None, None)
    async with sessionmaker() as session, session.begin():
        await session.execute(text("UPDATE job SET canonical_job_id = NULL"))
        await session.execute(
            text(_migration("0020_fold_dedup_title_location.py").BACKFILL_CANONICAL)
        )

    assert await canonicals(sessionmaker) == expected


async def test_index_version_moves_with_every_index_change_in_commit_order(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async def version() -> int | None:
        async with sessionmaker() as session:
            return await cache_store.index_version(session)

    indexer = make_indexer(sessionmaker)
    start = await version()
    await indexer.index(posting("workday", "x", FULL))
    created = await version()
    await sync(sessionmaker, "workday", {"other"})
    closed = await version()
    await sync(sessionmaker, "workday", {"x"})
    reopened = await version()
    assert start is not None and start < created < closed < reopened  # type: ignore[operator]

    async with sessionmaker() as first, first.begin():
        await repository.bump_index_version(first)
        async with sessionmaker() as second:
            await second.execute(text("SET lock_timeout = '200ms'"))
            with pytest.raises(DBAPIError):
                await repository.bump_index_version(second)
            await second.rollback()


async def test_a_missing_index_version_row_is_created_by_the_next_change(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    try:
        async with sessionmaker.begin() as session:
            await session.execute(text("DELETE FROM index_version"))
            assert await cache_store.index_version(session) is None
            await repository.bump_index_version(session)
            assert await cache_store.index_version(session) == 1
            await repository.bump_index_version(session)
            assert await cache_store.index_version(session) == 2
    finally:
        async with sessionmaker.begin() as session:
            await repository.bump_index_version(session)
