import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher import metrics
from jobmatcher.config import configure_tracing, get_settings
from jobmatcher.db import repository
from jobmatcher.db.session import get_sessionmaker
from jobmatcher.logs import get_logger, logging_scope

log = get_logger(__name__)


async def sweep_stale_jobs(
    sessionmaker: async_sessionmaker[AsyncSession],
    max_unseen: timedelta,
    every_s: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    s = get_settings()
    failures = 0
    while True:
        try:
            async with sessionmaker() as session, session.begin():
                closed = await repository.close_stale_jobs(session, max_unseen)
        except (SQLAlchemyError, OSError) as exc:
            failures += 1
            delay = s.retry_delay_s(failures)
            log.warning("stale-job sweep failed, retrying in %.0fs: %s", delay, exc)
            await sleep(delay)
            continue
        failures = 0
        if closed:
            log.info("closed %d jobs not listed for %s", closed, max_unseen)
        await sleep(every_s)


async def main() -> None:
    settings = get_settings()
    with logging_scope(settings.log_level, settings.log_format):
        configure_tracing()
        metrics.serve_from_env()
        max_unseen = timedelta(days=settings.job_max_unseen_days)
        log.info("worker started: closing open jobs not listed for %s", max_unseen)
        await sweep_stale_jobs(get_sessionmaker(), max_unseen, settings.stale_sweep_interval_s)


if __name__ == "__main__":
    asyncio.run(main())
