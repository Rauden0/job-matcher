import io
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

ROOT = Path(__file__).parents[2]


def offline_upgrade() -> list[str]:
    """`alembic upgrade head --sql`: rendered without a database."""
    output = io.StringIO()
    config = Config(str(ROOT / "alembic.ini"), output_buffer=output)
    config.set_main_option("script_location", str(ROOT / "alembic"))
    command.upgrade(config, "head", sql=True)
    return [line for line in output.getvalue().splitlines() if line and not line.startswith("--")]


def test_migrations_give_up_on_a_held_lock_and_a_runaway_statement() -> None:
    begin, lock, statement, first_migration, *_ = offline_upgrade()
    assert begin == "BEGIN;"
    assert lock == "SET lock_timeout = '5s';"
    assert statement == "SET statement_timeout = '10min';"
    assert "alembic_version" in first_migration


def test_the_timeouts_can_be_raised_for_a_long_migration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIGRATION_LOCK_TIMEOUT", "30s")
    monkeypatch.setenv("MIGRATION_STATEMENT_TIMEOUT", "1h")
    assert offline_upgrade()[1:3] == ["SET lock_timeout = '30s';", "SET statement_timeout = '1h';"]


def test_a_timeout_that_is_no_duration_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIGRATION_LOCK_TIMEOUT", "5s'; DROP TABLE job; --")
    with pytest.raises(ValueError, match="MIGRATION_LOCK_TIMEOUT"):
        offline_upgrade()
