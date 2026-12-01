import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fakes import Sleeps, Stop

from jobmatcher import metrics
from jobmatcher.config import get_settings
from jobmatcher.outbox import relay


class Outbox:
    """A sessionmaker whose sessions answer the oldest-row query from a script; an exception
    in the script is a failed connection."""

    def __init__(self, *answers: datetime | Exception | None) -> None:
        self.answers = list(answers)
        self.answer: datetime | None = None

    def __call__(self) -> "Outbox":
        return self

    async def __aenter__(self) -> "Outbox":
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        self.answer = answer
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def scalar(self, _statement: Any) -> datetime | None:
        return self.answer


class Oldest(metrics.Recorder):
    def __init__(self) -> None:
        self.seen: list[datetime | None] = []
        self.looked = asyncio.Event()

    def outbox_oldest(self, created_at: datetime | None) -> None:
        self.seen.append(created_at)
        self.looked.set()


@pytest.fixture
def oldest(monkeypatch: pytest.MonkeyPatch) -> Oldest:
    recorder = Oldest()
    monkeypatch.setattr(metrics, "recorder", recorder)
    return recorder


async def test_lag_watch_keeps_the_last_oldest_row_through_a_database_outage(
    oldest: Oldest,
) -> None:
    created = datetime.now(UTC) - timedelta(minutes=5)
    outbox = Outbox(created, OSError("connection refused"), OSError("connection refused"), None)
    sleeps = Sleeps(4)

    with pytest.raises(Stop):
        await relay.watch_lag(outbox, sleep=sleeps)  # type: ignore[arg-type]

    assert oldest.seen == [created, None]
    lag_check_s = get_settings().outbox_lag_check_s
    assert sleeps.delays == [lag_check_s, 1, 2, lag_check_s]


async def test_lag_is_watched_while_the_broker_is_unreachable(
    oldest: Oldest, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unreachable(_url: str) -> Any:
        await asyncio.Event().wait()

    monkeypatch.setattr(relay, "connect", unreachable)
    created = datetime.now(UTC) - timedelta(minutes=5)
    running = asyncio.create_task(relay.run(Outbox(created), "amqp://unreachable/"))  # type: ignore[arg-type]
    try:
        await asyncio.wait_for(oldest.looked.wait(), timeout=5)
    finally:
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    assert oldest.seen == [created]
