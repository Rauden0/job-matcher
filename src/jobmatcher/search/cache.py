import json
import sys
import time
from collections.abc import Awaitable, Callable, Hashable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher import metrics
from jobmatcher.caching import TtlCache
from jobmatcher.db.cache_store import index_version
from jobmatcher.search.hybrid import HitFit, SearchFilters, SearchHit

Version = Callable[[AsyncSession], Awaitable[Hashable]]

# The model object, its field dict, the numbers and the optional strings around the text.
_HIT_OVERHEAD_BYTES = 900
_FIT_OVERHEAD_BYTES = 300


def _fit_bytes(fit: HitFit | None) -> int:
    if fit is None:
        return 0
    return _FIT_OVERHEAD_BYTES + sum(sys.getsizeof(s) for s in fit.missing_required)


def hits_bytes(hits: tuple[SearchHit, ...]) -> int:
    """Roughly what the hits hold in memory; their strings make up most of it."""
    strings = sum(
        sys.getsizeof(h.title)
        + sys.getsizeof(h.company)
        + sys.getsizeof(h.url)
        + sys.getsizeof(h.snippet)
        + sys.getsizeof(h.location or "")
        + _fit_bytes(h.fit)
        for h in hits
    )
    return strings + _HIT_OVERHEAD_BYTES * len(hits) + sys.getsizeof(hits)


def filters_key(filters: SearchFilters) -> str:
    """Filters that search the same way share a key: list order does not matter, and the city
    (matched with ILIKE), skills (lowercased before matching) and deal-breakers (`exclude`,
    matched in lowercased text) ignore case. `lower()`, not `casefold()`, which also folds ß to
    ss where the city and skill filters do not."""
    values: dict[str, Any] = filters.model_dump()
    for name, value in values.items():
        if isinstance(value, list):
            values[name] = sorted({str(v).lower() for v in value})
    if filters.city is not None:
        values["city"] = filters.city.lower()
    return json.dumps(values, sort_keys=True)


class SearchCache:
    """Search responses for `ttl_s`, keyed by the request and the index version: a new or changed
    job is visible at once, other changes after at most `ttl_s`. Bounded by entries and by
    approximate bytes."""

    def __init__(
        self,
        max_entries: int,
        ttl_s: float,
        version: Version = index_version,
        *,
        max_bytes: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_s = ttl_s
        self.version = version
        self._hits: TtlCache[tuple[Any, ...], tuple[SearchHit, ...]] = TtlCache(
            max_entries, ttl_s, clock, max_weight=max_bytes, weigh=hits_bytes
        )
        metrics.recorder.cache_size("search", lambda: len(self._hits), lambda: self._hits.weight)

    def __len__(self) -> int:
        return len(self._hits)

    @property
    def bytes(self) -> int:
        return self._hits.weight

    async def fetch(
        self,
        session: AsyncSession,
        request: tuple[Hashable, ...],
        run: Callable[[], Awaitable[list[SearchHit]]],
    ) -> tuple[list[SearchHit], float]:
        """The hits and the seconds this cache still serves them for, which is as long as a
        browser or proxy may reuse the response; 0 when the cache is off."""
        if self.ttl_s <= 0:
            return await run(), 0
        key = (*request, await self.version(session))
        cached = self._hits.get_with_ttl(key)
        metrics.recorder.cache_lookup("search", cached is not None)
        if cached is not None:
            return list(cached[0]), cached[1]
        hits = tuple(await run())
        self._hits.put(key, hits)
        return list(hits), self.ttl_s
