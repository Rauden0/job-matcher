import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

import aio_pika
from aio_pika.abc import AbstractExchange, AbstractRobustConnection
from aio_pika.exceptions import AMQPException
from sqlalchemy import func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher import messaging, metrics
from jobmatcher.config import get_settings
from jobmatcher.db.models import Outbox
from jobmatcher.db.session import get_sessionmaker
from jobmatcher.domain import EventEnvelope
from jobmatcher.logs import get_logger, logging_scope

log = get_logger(__name__)


async def relay_batch(
    sessionmaker: async_sessionmaker[AsyncSession], exchange: AbstractExchange
) -> int:
    s = get_settings()
    async with sessionmaker() as session, session.begin():
        rows = (
            (
                await session.execute(
                    select(Outbox)
                    .where(Outbox.published_at.is_(None))
                    .order_by(Outbox.id)
                    .limit(s.outbox_batch_size)
                    .with_for_update(skip_locked=True)
                )
            )
            .scalars()
            .all()
        )

        for row in rows:
            event = envelope(row)
            await exchange.publish(
                messaging.message(
                    event.model_dump_json().encode(), message_id=event.event_id, type=event.type
                ),
                routing_key=row.topic,
                timeout=s.outbox_publish_timeout_s,
            )

        if rows:
            await session.execute(
                update(Outbox)
                .where(Outbox.id.in_([r.id for r in rows]))
                .values(published_at=func.now())
            )
    metrics.recorder.outbox_published(len(rows))
    return len(rows)


def envelope(row: Outbox) -> EventEnvelope[dict[str, Any]]:
    return EventEnvelope(
        event_id=str(row.id), type=row.topic, occurred_at=row.created_at, data=row.payload
    )


async def oldest_unpublished(sessionmaker: async_sessionmaker[AsyncSession]) -> datetime | None:
    async with sessionmaker() as session:
        return await session.scalar(
            select(func.min(Outbox.created_at)).where(Outbox.published_at.is_(None))
        )


async def watch_lag(
    sessionmaker: async_sessionmaker[AsyncSession],
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Feeds jobmatcher_outbox_lag_seconds apart from publishing, so the lag also grows while
    the broker is unreachable, a publish hangs or a batch keeps failing. Through a database
    outage the gauge keeps ageing from the oldest row seen last."""
    s = get_settings()
    failures = 0
    while True:
        try:
            metrics.recorder.outbox_oldest(await oldest_unpublished(sessionmaker))
        except (SQLAlchemyError, OSError, TimeoutError) as exc:
            failures += 1
            delay = s.retry_delay_s(failures)
            log.warning("outbox lag check failed, retrying in %.0fs: %s", delay, exc)
            await sleep(delay)
            continue
        failures = 0
        await sleep(s.outbox_lag_check_s)


async def relay_forever(
    sessionmaker: async_sessionmaker[AsyncSession],
    exchange: AbstractExchange,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Keeps relaying through database and broker outages; the robust connection reconnects
    underneath, and unpublished rows stay in the outbox until a batch succeeds."""
    s = get_settings()
    failures = 0
    while True:
        try:
            published = await relay_batch(sessionmaker, exchange)
        except (SQLAlchemyError, OSError, AMQPException, TimeoutError) as exc:
            failures += 1
            delay = s.retry_delay_s(failures)
            log.warning("outbox relay failed, retrying in %.0fs: %s", delay, exc)
            await sleep(delay)
            continue
        failures = 0
        if published:
            log.info("published %d events", published)
        else:
            await sleep(s.outbox_idle_sleep_s)


async def connect(url: str) -> AbstractRobustConnection:
    s = get_settings()
    failures = 0
    while True:
        try:
            return await aio_pika.connect_robust(url)
        except (AMQPException, OSError, TimeoutError) as exc:
            failures += 1
            delay = s.retry_delay_s(failures)
            log.warning("broker unavailable, retrying in %.0fs: %s", delay, exc)
            await asyncio.sleep(delay)


async def publish(sessionmaker: async_sessionmaker[AsyncSession], amqp_url: str) -> None:
    connection = await connect(amqp_url)
    async with connection:
        channel = await connection.channel(publisher_confirms=True)
        exchange = await messaging.declare_topology(channel)
        await relay_forever(sessionmaker, exchange)


async def run(sessionmaker: async_sessionmaker[AsyncSession], amqp_url: str) -> None:
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(watch_lag(sessionmaker))
        tasks.create_task(publish(sessionmaker, amqp_url))


async def main() -> None:
    settings = get_settings()
    with logging_scope(settings.log_level, settings.log_format):
        metrics.serve_from_env()
        await run(get_sessionmaker(), settings.amqp_url)


if __name__ == "__main__":
    asyncio.run(main())
