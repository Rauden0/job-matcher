from datetime import timedelta
from typing import Any

import pytest
from fakes import Sleeps, Stop
from sqlalchemy.exc import ArgumentError, DBAPIError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from jobmatcher.errors import retry_delay_s
from jobmatcher.ingest.worker import sweep_stale_jobs
from jobmatcher.outbox.relay import relay_forever
from jobmatcher.retention import Retention, is_transient, loop


class DownDatabase:
    """A sessionmaker whose every session fails to connect."""

    def __init__(self) -> None:
        self.attempts = 0

    def __call__(self) -> "DownDatabase":
        self.attempts += 1
        return self

    async def __aenter__(self) -> Any:
        raise OSError("connection refused")

    async def __aexit__(self, *_: object) -> None:
        return None

    def begin(self) -> "DownDatabase":
        return self()


def test_retry_delay_doubles_up_to_the_cap() -> None:
    assert [retry_delay_s(n, 1.0, 60.0) for n in (1, 2, 3, 7, 8, 30)] == [1, 2, 4, 60, 60, 60]


async def test_stale_sweep_backs_off_through_a_database_outage() -> None:
    database, sleeps = DownDatabase(), Sleeps(4)
    with pytest.raises(Stop):
        await sweep_stale_jobs(database, timedelta(days=7), 3600, sleep=sleeps)  # type: ignore[arg-type]
    assert sleeps.delays == [1, 2, 4, 8]
    assert database.attempts == 4


async def test_outbox_relay_backs_off_through_a_database_outage() -> None:
    database, sleeps = DownDatabase(), Sleeps(3)
    with pytest.raises(Stop):
        await relay_forever(database, object(), sleep=sleeps)  # type: ignore[arg-type]
    assert sleeps.delays == [1, 2, 4]


class RefusedStatement(Exception):
    def __init__(self, sqlstate: str) -> None:
        super().__init__(sqlstate)
        self.sqlstate = sqlstate


def database_error(sqlstate: str) -> DBAPIError:
    return DBAPIError("DELETE", None, RefusedStatement(sqlstate))


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (OSError("connection refused"), True),
        (PoolTimeout("pool exhausted"), True),
        (database_error("57014"), True),
        (database_error("40P01"), True),
        (database_error("42P01"), False),
        (database_error("28P01"), False),
        (ArgumentError("bad statement"), False),
    ],
)
def test_retention_retries_only_errors_that_pass_by_themselves(
    error: SQLAlchemyError | OSError, transient: bool
) -> None:
    assert is_transient(error) is transient


async def test_retention_ends_on_an_error_no_later_run_would_get_past() -> None:
    class MissingTable(DownDatabase):
        async def __aenter__(self) -> Any:
            raise database_error("42P01")

    retention = Retention(timedelta(days=30), timedelta(days=2), timedelta(days=7))
    with pytest.raises(DBAPIError):
        await loop(MissingTable(), retention, 3600, sleep=Sleeps(1))  # type: ignore[arg-type]


async def test_retention_keeps_running_through_a_database_outage() -> None:
    database, sleeps = DownDatabase(), Sleeps(2)
    retention = Retention(timedelta(days=30), timedelta(days=2), timedelta(days=7))
    with pytest.raises(Stop):
        await loop(database, retention, 3600, sleep=sleeps)  # type: ignore[arg-type]
    assert database.attempts == 2
