import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.cv.job_search import cached_search
from jobmatcher.db.models import EMBEDDING_DIM
from jobmatcher.domain import RawPosting
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.indexer import Indexer
from jobmatcher.search import hybrid
from jobmatcher.search.cache import SearchCache
from jobmatcher.search.embeddings import HashingEmbedder
from jobmatcher.search.hybrid import SearchFilters, SearchHit, search_jobs

pytestmark = pytest.mark.integration

EMBEDDER = HashingEmbedder(EMBEDDING_DIM)
QUERY = "python developer"

# external id, title, company, description. Every posting is a vector candidate for QUERY, so a
# search returns all of them but the excluded ones. Titles differ, so none is another's
# duplicate.
POSTINGS = [
    (
        "nights",
        "Python Developer",
        "acme",
        "<p>Backend team in Brno, Python and PostgreSQL.</p>"
        "<h3>Requirements</h3><ul><li>3+ years of Python</li></ul>"
        "<h3>Responsibilities</h3><ul><li>Noční směny podle rozpisu.</li></ul>",
    ),
    ("agency", "Backend Developer", "acme", "<p>Python backend. Prace pres Agenturu.</p>"),
    ("staffing", "Python Programmer", "Personální agentura Plus", "<p>Django and Python.</p>"),
    ("frontend", "Frontend Developer", "acme", "<p>JavaScript and React, some Python.</p>"),
    ("driver", "Driver", "acme", "<p>Řidičský průkaz sk. C, day shifts only.</p>"),
]
EVERY = {external_id for external_id, *_ in POSTINGS}


@pytest.fixture
async def indexed(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    indexer = Indexer(sessionmaker, HeuristicExtractor(), EMBEDDER)
    for external_id, title, company, body in POSTINGS:
        await indexer.index(
            RawPosting(
                kind="greenhouse",
                company=company,
                external_id=external_id,
                url=f"https://example.com/{external_id}",
                title=title,
                location="Brno",
                description_html=body,
            )
        )


def ids(hits: list[SearchHit]) -> set[str]:
    return {h.url.rsplit("/", 1)[1] for h in hits}


async def found(sessionmaker: async_sessionmaker[AsyncSession], *exclude: str) -> set[str]:
    async with sessionmaker() as session:
        hits = await search_jobs(session, EMBEDDER, QUERY, SearchFilters(exclude=list(exclude)))
    return ids(hits)


async def test_without_exclude_every_posting_is_found(
    sessionmaker: async_sessionmaker[AsyncSession], indexed: None
) -> None:
    assert await found(sessionmaker) == EVERY


async def test_a_term_in_a_later_chunk_drops_the_job(
    sessionmaker: async_sessionmaker[AsyncSession], indexed: None
) -> None:
    async with sessionmaker() as session:
        chunks = (
            await session.execute(
                text(
                    "SELECT c.ord FROM job_chunk c JOIN job j ON j.id = c.job_id"
                    " WHERE j.external_id = 'nights' AND c.content LIKE '%Noční směny%'"
                )
            )
        ).scalars()
        assert min(chunks) > 0
    assert await found(sessionmaker, "noční směny") == EVERY - {"nights"}


@pytest.mark.parametrize(
    ("term", "dropped"),
    [
        ("NOČNÍ SMĚNY", "nights"),
        ("nocni smeny", "nights"),
        # Accents in the term, none in the posting.
        ("Práce přes agenturu", "agency"),
        # The company is in every chunk.
        ("personalni AGENTURA", "staffing"),
        ("javascript", "frontend"),
        ("Day shifts", "driver"),
    ],
)
async def test_case_and_accents_do_not_matter(
    sessionmaker: async_sessionmaker[AsyncSession], indexed: None, term: str, dropped: str
) -> None:
    assert await found(sessionmaker, term) == EVERY - {dropped}


@pytest.mark.parametrize(
    "term",
    [
        "java",  # JavaScript is one word
        "agentur",  # the start of Agenturu
        "směny noční",  # the words, not in that order
        "C#",  # "sk. C" is a C, not a C#
        "!!!",
    ],
)
async def test_a_term_matches_only_whole_words(
    sessionmaker: async_sessionmaker[AsyncSession], indexed: None, term: str
) -> None:
    assert await found(sessionmaker, term) == EVERY


async def test_several_terms_drop_every_job_that_has_any(
    sessionmaker: async_sessionmaker[AsyncSession], indexed: None
) -> None:
    assert await found(sessionmaker, "Noční směny", "C#", "react") == EVERY - {"nights", "frontend"}


async def test_the_deal_breakers_are_part_of_the_cache_key(
    sessionmaker: async_sessionmaker[AsyncSession], indexed: None
) -> None:
    cache = SearchCache(16, 60)

    async def search(filters: SearchFilters) -> set[str]:
        async with sessionmaker() as session:
            hits, _ = await cached_search(
                session, EMBEDDER, cache, QUERY, filters, k=10, mode="hybrid"
            )
        return ids(hits)

    assert await search(SearchFilters()) == EVERY
    assert await search(SearchFilters(exclude=["Noční směny"])) == EVERY - {"nights"}
    # The same terms in another case are the same search, served from the cache.
    assert await search(SearchFilters(exclude=["noční SMĚNY"])) == EVERY - {"nights"}
    assert len(cache) == 2


async def test_the_plan_reads_the_folded_index_once_and_keeps_the_hnsw_scan(
    sessionmaker: async_sessionmaker[AsyncSession], indexed: None
) -> None:
    filters = SearchFilters(exclude=["noční směny", "C#"])
    statement = await hybrid._statement(EMBEDDER, QUERY, filters, 10, "hybrid", False)
    assert statement is not None
    sql, params = statement
    async with sessionmaker() as session:
        # Plan as on a realistically sized table, where scanning job_chunk would cost most.
        for setting in ("enable_seqscan", "enable_sort"):
            await session.execute(text(f"SET LOCAL {setting} = off"))
        plan = "\n".join((await session.execute(text(f"EXPLAIN {sql}"), params)).scalars())
    assert "job_chunk_folded_tsv" in plan, plan
    # Built once per list and probed as a hash, not run again for every candidate.
    assert "hashed SubPlan" in plan, plan
    # The vector list still walks the HNSW index in distance order.
    assert "job_chunk_embedding" in plan, plan
