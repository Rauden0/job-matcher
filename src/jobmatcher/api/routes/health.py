import asyncio
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from jobmatcher.config import get_settings
from jobmatcher.db.session import get_engine
from jobmatcher.logs import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["health"])


class Readiness:
    """Checks the database at most once per `cache_s`, however often /readyz is called. The API
    does not use the broker (only the outbox relay does, watched through
    `jobmatcher_outbox_lag_seconds`), so a broker outage does not make it unready."""

    def __init__(
        self, cache_s: float | None = None, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.cache_s = get_settings().readiness_cache_s if cache_s is None else cache_s
        self.clock = clock
        self._checked: tuple[float, dict[str, str]] | None = None
        self._lock = asyncio.Lock()

    async def checks(self) -> dict[str, str]:
        async with self._lock:
            if self._checked is None or self.clock() >= self._checked[0]:
                results = {"database": await self._database()}
                self._checked = (self.clock() + self.cache_s, results)
            return dict(self._checked[1])

    async def _database(self) -> str:
        try:
            async with get_engine().connect() as conn:
                await conn.execute(text("SELECT 1"))
        except (SQLAlchemyError, OSError) as exc:
            log.warning("readiness: database unavailable: %s", exc)
            return "unavailable"
        return "ok"


@lru_cache
def get_readiness() -> Readiness:
    return Readiness()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(
    response: Response, readiness: Annotated[Readiness, Depends(get_readiness)]
) -> dict[str, str]:
    checks = await readiness.checks()
    if any(v != "ok" for v in checks.values()):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return checks
