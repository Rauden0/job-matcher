import json
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from jobmatcher.config import get_settings
from jobmatcher.db import repository
from jobmatcher.ingest.listing_sync import sync_listing


async def test_malformed_event_is_dropped() -> None:
    assert await sync_listing(async_sessionmaker(), b'{"kind": "greenhouse"}') is None


async def test_unknown_encoding_is_dropped() -> None:
    assert await sync_listing(async_sessionmaker(), b"{}", "br") is None


class FakeSession:
    """Session and transaction at once; `execute` records statements and claims nothing."""

    def __init__(self) -> None:
        self.statements: list[object] = []

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def begin(self) -> "FakeSession":
        return self

    async def execute(self, statement: object, *_: object) -> "FakeSession":
        self.statements.append(statement)
        return self

    def first(self) -> None:
        return None


class RecordingRepository:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, result: repository.ListingSync) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []
        monkeypatch.setattr(repository, "get_or_create_source", self.get_or_create_source)
        monkeypatch.setattr(repository, "sync_listing", self.sync_listing)

    async def get_or_create_source(self, _: object, kind: str, company: str) -> int:
        return 5

    async def sync_listing(self, _: object, *args: object, **kwargs: object) -> Any:
        self.calls.append({"args": args, **kwargs})
        return self.result


def body(**fields: object) -> bytes:
    event = {"kind": "jobscz", "source": "jobs.cz", "external_ids": ["1"], "complete": True}
    return json.dumps({**event, **fields}).encode()


async def test_listing_without_a_scope_is_scoped_to_its_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = RecordingRepository(monkeypatch, repository.ListingSync(0, 1))

    result = await sync_listing(FakeSession, body())  # type: ignore[arg-type]

    assert result == repository.ListingSync(0, 1)
    [call] = repo.calls
    assert call["args"] == (5, {"1"}, True, None)
    assert call["scope"] == "jobs.cz"
    assert call["forget_after"] == timedelta(days=get_settings().job_max_unseen_days)


async def test_listing_scope_is_passed_on(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = RecordingRepository(monkeypatch, repository.ListingSync(0, 0))

    await sync_listing(FakeSession, body(scope="jobscz-lekar-brno"))  # type: ignore[arg-type]

    assert repo.calls[0]["scope"] == "jobscz-lekar-brno"


async def test_stale_listing_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    RecordingRepository(monkeypatch, repository.ListingSync(0, 0, stale=True))

    with caplog.at_level("INFO"):
        result = await sync_listing(
            FakeSession,  # type: ignore[arg-type]
            body(scope="jobscz-lekar-brno", crawled_at="2026-11-01T08:00:00Z"),
        )

    assert result is not None and result.stale
    assert "jobscz-lekar-brno: ignored a listing crawled at 2026-11-01" in caplog.text


async def test_empty_scope_is_malformed(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = RecordingRepository(monkeypatch, repository.ListingSync(0, 0))

    assert await sync_listing(FakeSession, body(scope="")) is None  # type: ignore[arg-type]
    assert repo.calls == []


async def test_empty_listing_touches_nothing() -> None:
    session = FakeSession()

    result = await repository.sync_listing(session, 1, set(), True, scope="s")  # type: ignore[arg-type]

    assert result == repository.ListingSync(0, 0)
    assert session.statements == []


async def test_stale_listing_stops_after_the_claim() -> None:
    session = FakeSession()

    result = await repository.sync_listing(session, 1, {"1"}, True, scope="s")  # type: ignore[arg-type]

    assert result == repository.ListingSync(0, 0, stale=True)
    lock, claim = session.statements
    assert "pg_advisory_xact_lock" in str(lock)
    assert "listing_scope" in str(claim)
