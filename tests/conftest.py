import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from jobmatcher.api import deps
from jobmatcher.config import get_settings
from jobmatcher.db.session import get_engine, get_sessionmaker

# Integration and e2e tests truncate tables, so they never run against the database in .env:
# they use TEST_DATABASE_URL (default: jobmatcher_test on localhost) and refuse any other name.
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://jobmatcher:jobmatcher@localhost:5432/jobmatcher_test"
)
if not (make_url(TEST_DATABASE_URL).database or "").endswith("_test"):
    raise pytest.UsageError(f"TEST_DATABASE_URL must name a *_test database: {TEST_DATABASE_URL}")
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
# GitHub Actions sets CI=true. There a skipped DB-backed test would pass a run that tested
# nothing, so a missing database fails instead.
REQUIRE_DB = os.environ.get("REQUIRE_DB") == "1" or os.environ.get("CI") == "true"
# Tests install their own in-memory tracer; never export to whatever .env points at.
os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = ""
# Session mode with a key made per run, and a cookie the http:// test clients send back.
os.environ["AUTH_MODE"] = "session"
os.environ["SESSION_SECRET"] = ""
os.environ["AUTH_INSECURE_DEV"] = "true"
os.environ["SESSION_COOKIE_SECURE"] = "false"
for cached in (get_settings, get_engine, get_sessionmaker):
    cached.cache_clear()

LEVELS = {Path(__file__).parent / name: name for name in ("integration", "e2e")}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        for directory, marker in LEVELS.items():
            if directory in Path(item.path).parents:
                item.add_marker(marker)


@pytest.fixture(autouse=True)
def fresh_limits() -> None:
    """Rate windows and caches live in the process; every test starts with empty ones."""
    for cached in (
        deps.get_rate_store,
        deps.get_request_limiter,
        deps.get_search_cache,
        deps.get_stream_slots,
        deps.get_duplicate_guard,
        deps.get_answer_cache,
        deps.get_captcha,
        deps.get_auth_failures,
        deps.get_login,
    ):
        cached.cache_clear()


@pytest.fixture
async def sessionmaker() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Fresh, empty tables per test. Expects `alembic upgrade head` against TEST_DATABASE_URL.
    Only an unreachable server skips, and not in CI; any other database error fails."""
    engine = create_async_engine(TEST_DATABASE_URL)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                # CASCADE: tables referencing these (chat_answer_cache) are emptied too.
                text(
                    "TRUNCATE outbox, cv, job_chunk, job, source, llm_usage, users"
                    " RESTART IDENTITY CASCADE"
                )
            )
    except OSError as exc:  # refused, unknown host, timed out
        await engine.dispose()
        if REQUIRE_DB:
            pytest.fail(f"database not available, and CI or REQUIRE_DB=1 needs it: {exc}")
        pytest.skip(f"database not available: {exc}")
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()
