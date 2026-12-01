import asyncio
import os
import re

from alembic import context
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from jobmatcher.config import get_settings
from jobmatcher.db.models import Base

target_metadata = Base.metadata


def _duration(name: str, default: str) -> str:
    value = os.environ.get(name, default)
    if not re.fullmatch(r"[0-9]+(ms|s|min|h)?", value):
        raise ValueError(f"{name} must be a duration such as 5s or 10min, not {value!r}")
    return value


# Deploys migrate the live database. A migration that waits for a lock queues every later
# query on the table behind it, so it gives up after MIGRATION_LOCK_TIMEOUT and the deploy
# fails (run it again); MIGRATION_STATEMENT_TIMEOUT bounds a runaway statement. Raise them in
# .env for a migration known to take longer, such as an index rebuild.
LOCK_TIMEOUT = _duration("MIGRATION_LOCK_TIMEOUT", "5s")
STATEMENT_TIMEOUT = _duration("MIGRATION_STATEMENT_TIMEOUT", "10min")


def _migrate() -> None:
    with context.begin_transaction():
        context.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        context.execute(f"SET statement_timeout = '{STATEMENT_TIMEOUT}'")
        context.run_migrations()


def run_migrations_offline() -> None:
    context.configure(url=get_settings().database_url, target_metadata=target_metadata)
    _migrate()


def _run(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    _migrate()


async def run_migrations_online() -> None:
    engine = create_async_engine(get_settings().database_url)
    async with engine.connect() as connection:
        await connection.run_sync(_run)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
