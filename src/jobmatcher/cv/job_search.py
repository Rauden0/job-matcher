import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.caching import normalize_text
from jobmatcher.cv.fit import with_fit
from jobmatcher.cv.service import owned_cv
from jobmatcher.search.cache import SearchCache, filters_key
from jobmatcher.search.embeddings import Embedder
from jobmatcher.search.hybrid import (
    Mode,
    SearchFilters,
    SearchHit,
    search_jobs,
    with_short_snippets,
)


async def cached_search(
    session: AsyncSession,
    embedder: Embedder,
    cache: SearchCache,
    query: str,
    filters: SearchFilters,
    *,
    k: int,
    mode: Mode,
    own_cv: tuple[uuid.UUID, str] | None = None,
) -> tuple[list[SearchHit], float]:
    """Hits with short snippets and, for `own_cv` (a CV id and its caller), each one's fit;
    with them, the seconds the cache still serves them for. Someone else's CV is a NotFound."""
    # Checked before the cache, so a deleted or foreign CV never gets a cached response.
    cv = None if own_cv is None else await owned_cv(session, *own_cv)
    query = normalize_text(query)

    async def run() -> list[SearchHit]:
        hits = with_short_snippets(
            await search_jobs(session, embedder, query, filters, k=k, mode=mode)
        )
        return hits if cv is None else await with_fit(session, cv, hits)

    # The fit belongs to one person's CV, so its owner is part of the key.
    key = (query, filters_key(filters), k, mode, own_cv)
    return await cache.fetch(session, key, run)
