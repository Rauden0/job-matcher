import asyncio
from dataclasses import dataclass

from sqlalchemy.exc import DataError, DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.db import repository
from jobmatcher.domain import MAX_DESCRIPTION_CHARS, ExtractionStatus, JobFacts, RawPosting
from jobmatcher.errors import BudgetExceeded, ExtractionError, LLMError, PostingRejected
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.chunking import TokenCounter, chunk_posting, profile_chunk, token_counter
from jobmatcher.ingest.extraction import EXTRACTION_VERSION, Extractor
from jobmatcher.ingest.normalize import content_hash, html_to_text
from jobmatcher.logs import get_logger
from jobmatcher.search.embeddings import Embedder

log = get_logger(__name__)


@dataclass(frozen=True)
class IndexResult:
    job_id: int
    changed: bool


# SQLSTATE classes that the same posting meets on every attempt: 22 data exception (a value
# out of range or not valid for its type), 54 program limit exceeded (an index row too big).
_CONTENT_SQLSTATE_CLASSES = ("22", "54")


def refused_for_content(exc: DBAPIError) -> bool:
    # asyncpg's errors reach SQLAlchemy as its generic Error, so the class is in the SQLSTATE.
    sqlstate = getattr(exc.orig, "sqlstate", None)
    by_state = isinstance(sqlstate, str) and sqlstate.startswith(_CONTENT_SQLSTATE_CLASSES)
    return by_state or isinstance(exc, DataError)


def description_text(html: str) -> str:
    return html_to_text(html)[:MAX_DESCRIPTION_CHARS]


class Indexer:
    """Turns a raw posting into a stored, searchable job. Idempotent per (source, external_id)."""

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        extractor: Extractor,
        embedder: Embedder,
        defer_extraction: bool = False,
        count_tokens: TokenCounter | None = None,
    ) -> None:
        self.sessionmaker = sessionmaker
        self.extractor = extractor
        self.embedder = embedder
        self.defer_extraction = defer_extraction
        self.count_tokens = count_tokens or token_counter(embedder.model_name)

    async def index(self, posting: RawPosting) -> IndexResult:
        """Raises PostingRejected when the database refuses the posting for its content."""
        try:
            return await self._index(posting)
        except DBAPIError as exc:
            if not refused_for_content(exc):
                raise
            raise PostingRejected("the posting cannot be stored") from exc

    async def _index(self, posting: RawPosting) -> IndexResult:
        # A large posting takes long to parse and split; the event loop serves chat meanwhile.
        text = await asyncio.to_thread(description_text, posting.description_html)
        digest = content_hash(posting.title, posting.location, text)

        async with self.sessionmaker() as session, session.begin():
            source_id = await repository.get_or_create_source(
                session, posting.kind, posting.source or posting.company
            )
            existing = await repository.find_job(session, source_id, posting.external_id)
            if existing is not None and repository.is_stale(existing, posting.crawled_at):
                log.info("ignoring stale %s/%s", posting.company, posting.external_id)
                return IndexResult(existing.id, changed=False)
            # The company is part of the chunks and the duplicate key, so a new one re-indexes;
            # a new link alone is just stored.
            if (
                existing is not None
                and existing.content_hash == digest
                and existing.company == posting.company
            ):
                new_url = posting.url if posting.url != existing.url else None
                await repository.touch_job(
                    session, existing.id, posting.crawled_at, new_url=new_url
                )
                # Looked up after the touch holds the row, so retention cannot take them now.
                # A long-closed job without chunks is indexed again below.
                if await repository.has_chunks(session, existing.id):
                    return IndexResult(existing.id, changed=False)

        # Slow work (LLM, embeddings) happens outside of any open transaction.
        facts, status, attempted = await self._extract(posting, text)
        chunks = await asyncio.to_thread(
            chunk_posting, posting.title, posting.company, text, self.count_tokens
        )
        profile = profile_chunk(posting.title, posting.company, facts, len(chunks))
        if profile is not None:
            chunks.append(profile)
        embeddings = await self.embedder.embed_documents([c.content for c in chunks])

        record = repository.PostingRecord(
            kind=posting.kind,
            company=posting.company,
            external_id=posting.external_id,
            url=posting.url,
            title=posting.title,
            location=posting.location,
            description=text,
            content_hash=digest,
            crawled_at=posting.crawled_at,
            source=posting.source,
        )
        derivation = repository.Derivation(
            EXTRACTION_VERSION if status == "ok" else None, self.embedder.model_name
        )
        async with self.sessionmaker() as session, session.begin():
            job_id = await repository.upsert_job(
                session,
                source_id,
                record,
                facts,
                status,
                chunks,
                embeddings,
                derivation,
                failed_attempt=status == "fallback" and attempted,
            )
            if job_id is None:
                log.info("newer %s/%s indexed meanwhile", posting.company, posting.external_id)
                newer = await repository.find_job(session, source_id, posting.external_id)
                # upsert_job changes nothing only on conflict with this row, which the
                # transaction holds; jobs are never deleted.
                assert newer is not None
                return IndexResult(newer.id, changed=False)
        return IndexResult(job_id, changed=True)

    async def _extract(
        self, posting: RawPosting, text: str
    ) -> tuple[JobFacts, ExtractionStatus, bool]:
        """The facts, their status and whether a model was asked for them."""
        heuristic = HeuristicExtractor()
        if self.defer_extraction:
            facts = await heuristic.extract(posting.title, posting.location, text)
            return facts, "pending", False
        attempted = True
        try:
            facts = await self.extractor.extract(posting.title, posting.location, text)
            if isinstance(self.extractor, HeuristicExtractor):
                return facts, "heuristic", False
            return facts, "ok", True
        except (LLMError, ExtractionError, BudgetExceeded) as exc:
            # A spent budget means no call was made, so it costs the posting no retry.
            attempted = not isinstance(exc, BudgetExceeded)
            log.warning(
                "extraction failed for %s/%s, using heuristics: %s",
                posting.company,
                posting.external_id,
                exc,
            )
        facts = await heuristic.extract(posting.title, posting.location, text)
        return facts, "fallback", attempted
