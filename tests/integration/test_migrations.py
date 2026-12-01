import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.db import users
from jobmatcher.db.models import Cv, User
from jobmatcher.db.users import Identity

ROOT = Path(__file__).parents[2]
BEFORE_USERS = "0010"
RANDOM_VERSIONS = "0014"


def identity(subject: str) -> Identity:
    return Identity("github", subject, None, None, None)


def cv(owner_id: str) -> Cv:
    return Cv(raw_text="cv", profile={}, owner_id=owner_id)


def alembic_config() -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    return config


async def migrate(
    sessionmaker: async_sessionmaker[AsyncSession], direction: str, revision: str
) -> None:
    """env.py runs its own event loop, so alembic gets a thread. Pooled connections are closed
    first: their cached statements would name the tables the migration replaces."""
    await sessionmaker.kw["bind"].dispose()
    step = command.upgrade if direction == "upgrade" else command.downgrade
    await asyncio.to_thread(step, alembic_config(), revision)


@pytest.fixture
async def migrated(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """The schema is back at head after the test, whatever it did."""
    try:
        yield sessionmaker
    finally:
        await migrate(sessionmaker, "upgrade", "head")


async def test_users_down_and_up_hands_no_session_or_cv_to_the_next_account(
    migrated: async_sessionmaker[AsyncSession],
) -> None:
    async with migrated() as session:
        earlier = await users.upsert_user(session, identity("1"))
        session.add_all([cv(users.principal_of(earlier.id)), cv("session:anonymous")])
        await session.commit()

    await migrate(migrated, "downgrade", BEFORE_USERS)
    await migrate(migrated, "upgrade", "head")

    async with migrated() as session:
        later = await users.upsert_user(session, identity("2"))
        await session.commit()
        assert later.id == earlier.id
        assert not await users.session_valid(session, earlier.id, earlier.session_version)
        owners = (await session.execute(select(Cv.owner_id))).scalars().all()
    assert owners == ["session:anonymous"]


async def test_random_versions_migration_deletes_cvs_whose_account_is_gone(
    migrated: async_sessionmaker[AsyncSession],
) -> None:
    async with migrated() as session:
        user = await users.upsert_user(session, identity("1"))
        session.add_all([cv(users.principal_of(user.id)), cv("user:999"), cv("session:a")])
        await session.commit()
    script = ScriptDirectory.from_config(alembic_config()).get_revision(RANDOM_VERSIONS)
    assert script is not None and isinstance(script.down_revision, str)

    await migrate(migrated, "downgrade", script.down_revision)
    await migrate(migrated, "upgrade", "head")

    async with migrated() as session:
        owners = set((await session.execute(select(Cv.owner_id))).scalars().all())
        version = await session.scalar(select(User.session_version).where(User.id == user.id))
    assert owners == {users.principal_of(user.id), "session:a"}
    assert version == user.session_version % 2**30
