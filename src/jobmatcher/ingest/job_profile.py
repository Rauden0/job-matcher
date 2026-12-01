from dataclasses import dataclass

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.db.models import Job, JobChunk
from jobmatcher.db.repository import add_updated_events
from jobmatcher.domain import JobFacts
from jobmatcher.ingest.chunking import PROFILE_SECTION, profile_chunk
from jobmatcher.ingest.extraction import extracted_columns
from jobmatcher.search.embeddings import Embedder


@dataclass(frozen=True, slots=True)
class EmbeddedProfile:
    """The profile chunk of `facts` for the job as it was read: a changed company (part of
    the chunk, not of the content hash) leaves the job to its newer index."""

    company: str
    content: str | None
    embedding: list[float] | None
    embedding_model: str


async def embed_profile(
    embedder: Embedder, title: str, company: str, facts: JobFacts
) -> EmbeddedProfile:
    chunk = profile_chunk(title, company, facts, 0)
    if chunk is None:
        return EmbeddedProfile(company, None, None, embedder.model_name)
    [embedding] = await embedder.embed_documents([chunk.content])
    return EmbeddedProfile(company, chunk.content, embedding, embedder.model_name)


async def write_llm_facts(
    session: AsyncSession,
    job_id: int,
    content_hash: bytes,
    facts: JobFacts,
    profile: EmbeddedProfile,
) -> bool:
    """Facts, profile chunk and a job.updated event in the caller's transaction; False,
    writing nothing, when the job changed since it was read."""
    stmt = (
        update(Job)
        .where(Job.id == job_id, Job.content_hash == content_hash, Job.company == profile.company)
        .values(**extracted_columns(facts))
        .returning(Job.id)
    )
    if (await session.execute(stmt)).scalar_one_or_none() is None:
        return False
    await add_updated_events(session, [job_id])
    await session.execute(
        delete(JobChunk).where(JobChunk.job_id == job_id, JobChunk.section == PROFILE_SECTION)
    )
    if profile.content is None or profile.embedding is None:
        return True
    next_ord = select(func.coalesce(func.max(JobChunk.ord) + 1, 0)).where(JobChunk.job_id == job_id)
    session.add(
        JobChunk(
            job_id=job_id,
            ord=(await session.execute(next_ord)).scalar_one(),
            section=PROFILE_SECTION,
            content=profile.content,
            embedding=profile.embedding,
            embedding_model=profile.embedding_model,
        )
    )
    return True
