import argparse
import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher import metrics
from jobmatcher.config import get_settings
from jobmatcher.db import cache_store, repository
from jobmatcher.db.session import get_sessionmaker, limit_statement_time
from jobmatcher.logs import get_logger, logging_scope

log = get_logger(__name__)

STATEMENT_TIMEOUT = timedelta(minutes=5)
# Postgres errors that pass by themselves: a lost connection (08), a serialization failure or
# deadlock (40), exhausted resources (53), a lock not available (55P03), a statement timeout or
# a restart (57), an I/O error (58) and the read-only server of a failover (25006).
_TRANSIENT_SQLSTATES = ("08", "40", "53", "55P03", "57", "58", "25006")


@dataclass(frozen=True, slots=True)
class Retention:
    cv: timedelta
    usage_client: timedelta
    outbox: timedelta
    closed_chunks: timedelta = timedelta(days=90)


@dataclass(frozen=True, slots=True)
class Purged:
    cvs: int
    usage_clients: int
    outbox: int
    cache_rows: int = 0
    job_chunks: int = 0


async def purge(
    sessionmaker: async_sessionmaker[AsyncSession], retention: Retention, now: datetime
) -> Purged:
    async with sessionmaker.begin() as session:
        await limit_statement_time(session, STATEMENT_TIMEOUT)
        cvs = await repository.delete_expired_cvs(session, now, retention.cv)
        clients = await repository.forget_usage_clients_before(
            session, now - retention.usage_client
        )
        outbox = await repository.delete_outbox_published_before(session, now - retention.outbox)
        cache_rows = await cache_store.delete_expired(session, now)
        job_chunks = await repository.delete_closed_chunks_before(
            session, now - retention.closed_chunks
        )
    metrics.recorder.retention_succeeded()
    log.info(
        "retention_purge cvs=%d usage_clients=%d outbox=%d cache_rows=%d job_chunks=%d",
        cvs,
        clients,
        outbox,
        cache_rows,
        job_chunks,
        extra={
            "event": "retention_purge",
            "cvs": cvs,
            "usage_clients": clients,
            "outbox": outbox,
            "cache_rows": cache_rows,
            "job_chunks": job_chunks,
        },
    )
    return Purged(cvs, clients, outbox, cache_rows, job_chunks)


def is_transient(exc: SQLAlchemyError | OSError) -> bool:
    if isinstance(exc, OSError | PoolTimeout):
        return True
    if not isinstance(exc, DBAPIError):
        return False
    sqlstate = getattr(exc.orig, "sqlstate", None)
    if exc.connection_invalidated:
        return True
    if isinstance(sqlstate, str):
        return sqlstate.startswith(_TRANSIENT_SQLSTATES)
    return isinstance(exc, InterfaceError | OperationalError)


async def loop(
    sessionmaker: async_sessionmaker[AsyncSession],
    retention: Retention,
    every_s: float | None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """A single run (no ``every_s``) fails loudly. A periodic one retries a transient failure
    at the next run and ends on any other, which no later run would get past."""
    if every_s is None:
        await purge(sessionmaker, retention, datetime.now(UTC))
        return
    while True:
        try:
            await purge(sessionmaker, retention, datetime.now(UTC))
        except (SQLAlchemyError, OSError) as exc:
            if not is_transient(exc):
                raise
            log.warning("retention purge failed, retrying in %.0fs: %s", every_s, exc)
        await sleep(every_s)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=float, default=None, help="seconds between runs")
    args = parser.parse_args(argv)
    settings = get_settings()
    retention = Retention(
        cv=settings.cv_lifetime(),
        usage_client=timedelta(days=settings.usage_client_retention_days),
        outbox=timedelta(days=settings.outbox_retention_days),
        closed_chunks=timedelta(days=settings.closed_job_chunk_retention_days),
    )
    with logging_scope(settings.log_level, settings.log_format):
        if args.every is not None:
            metrics.serve_from_env()
        asyncio.run(loop(get_sessionmaker(), retention, args.every))


if __name__ == "__main__":
    main()
