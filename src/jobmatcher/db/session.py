from datetime import timedelta
from functools import lru_cache
from typing import Any, cast

from sqlalchemy import CursorResult, Delete, Update, func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from jobmatcher.config import get_settings


@lru_cache
def get_engine() -> AsyncEngine:
    s = get_settings()
    return create_async_engine(
        s.database_url,
        # A failed statement's error would otherwise quote its parameters, CV text included,
        # into the log.
        hide_parameters=True,
        pool_pre_ping=True,
        pool_size=s.db_pool_size,
        max_overflow=s.db_max_overflow,
        pool_timeout=s.db_pool_timeout_s,
    )


@lru_cache
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), expire_on_commit=False)


async def limit_statement_time(session: AsyncSession, limit: timedelta) -> None:
    """Postgres cancels any statement of the current transaction that runs longer."""
    milliseconds = str(round(limit.total_seconds() * 1000))
    await session.execute(select(func.set_config("statement_timeout", milliseconds, True)))


async def affected_rows(session: AsyncSession, statement: Delete | Update) -> int:
    """Runs a bulk DELETE or UPDATE and counts its rows without fetching them."""
    result = cast(CursorResult[Any], await session.execute(statement))
    return result.rowcount
