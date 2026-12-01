from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.db import users
from jobmatcher.db.models import Cv, User
from jobmatcher.db.users import Identity

pytestmark = pytest.mark.integration

REPLAY = (Path(__file__).parents[2] / "deploy" / "restore-erasures.sql").read_text("utf-8")
# The tables the runbook creates and fills from the replaced database.
KEPT = (
    "CREATE TABLE restore_kept_cv (id uuid PRIMARY KEY);"
    " CREATE TABLE restore_kept_account (provider text, subject text,"
    " PRIMARY KEY (provider, subject))"
)


@pytest.fixture
async def database(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[asyncpg.Connection]:
    url = sessionmaker.kw["bind"].url.set(drivername="postgresql")
    connection = await asyncpg.connect(url.render_as_string(hide_password=False))
    try:
        await connection.execute("DROP TABLE IF EXISTS restore_kept_cv, restore_kept_account")
        await connection.execute(KEPT)
        yield connection
    finally:
        await connection.execute("DROP TABLE IF EXISTS restore_kept_cv, restore_kept_account")
        await connection.close()


async def restored(
    sessionmaker: async_sessionmaker[AsyncSession], *subjects: str
) -> tuple[list[User], list[Cv]]:
    """One account per subject, each with one CV, plus an anonymous session's CV."""
    async with sessionmaker() as session, session.begin():
        accounts = [
            await users.upsert_user(session, Identity("github", s, None, None, None))
            for s in subjects
        ]
        cvs = [
            Cv(raw_text="cv", profile={}, owner_id=owner)
            for owner in [*(users.principal_of(a.id) for a in accounts), "session:a"]
        ]
        session.add_all(cvs)
    return accounts, cvs


async def remaining(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> tuple[dict[str, int], set[str]]:
    async with sessionmaker() as session:
        accounts = dict((await session.execute(select(User.subject, User.session_version))).all())
        owners = set((await session.execute(select(Cv.owner_id))).scalars().all())
    return accounts, {o for o in owners if o is not None}


async def test_what_was_erased_after_the_dump_is_deleted_again_and_sessions_end(
    sessionmaker: async_sessionmaker[AsyncSession], database: asyncpg.Connection
) -> None:
    [kept, _], [kept_cv, *_] = await restored(sessionmaker, "1", "2")
    # The replaced database still had account 1 with its CV, and a later account 3; account 2
    # was deleted and the anonymous CV expired after the dump.
    await database.execute("INSERT INTO restore_kept_cv VALUES ($1)", kept_cv.id)
    await database.executemany(
        "INSERT INTO restore_kept_account VALUES ($1, $2)", [("github", "1"), ("github", "3")]
    )

    await database.execute(REPLAY)

    accounts, owners = await remaining(sessionmaker)
    assert set(accounts) == {"1"}
    assert accounts["1"] != kept.session_version
    assert owners == {users.principal_of(kept.id)}
    assert await database.fetchval("SELECT to_regclass('restore_kept_cv')") is None


async def test_a_new_servers_database_replays_nothing_but_still_ends_sessions(
    sessionmaker: async_sessionmaker[AsyncSession], database: asyncpg.Connection
) -> None:
    [first, second], _ = await restored(sessionmaker, "1", "2")
    # A new server's database: one sign-up of its own, nothing from the dump.
    await database.execute("INSERT INTO restore_kept_account VALUES ('google', 'x')")

    await database.execute(REPLAY)

    accounts, owners = await remaining(sessionmaker)
    assert set(accounts) == {"1", "2"}
    assert accounts["1"] != first.session_version and accounts["2"] != second.session_version
    assert len(owners) == 3
