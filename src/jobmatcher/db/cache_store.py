import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import ColumnElement, Text, and_, cast, delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.db.models import (
    ChatAnswerCache,
    IndexVersion,
    Job,
    RateLimit,
    UsedLoginState,
)
from jobmatcher.db.session import affected_rows


async def index_version(session: AsyncSession) -> int | None:
    """Changes whenever the job index does, in commit order: every transaction that writes a
    job.created / job.updated / job.closed event increments it last, holding the row lock
    until commit, except fact re-extraction (batch, reextract), which increments it once after
    its last job. None until the first increment when the row is missing
    (`bump_index_version` creates it)."""
    return (await session.execute(select(IndexVersion.version))).scalar_one_or_none()


# What a tool shows of a job and the content hash does not cover; re-extraction changes facts.
_FACTS_HASH = func.md5(
    cast(
        func.jsonb_build_array(
            Job.company,
            Job.seniority,
            Job.years_required_min,
            Job.remote_policy,
            Job.office_city,
            Job.salary_min,
            Job.salary_max,
            Job.currency,
            Job.contract_type,
            Job.tech_stack,
            Job.required_skills,
            Job.nice_to_have_skills,
        ),
        Text,
    )
)


async def cached_answer(session: AsyncSession, key: bytes, now: datetime) -> dict[str, Any] | None:
    """`{"events": [...], "jobs": [...]}`; None also for a row in an older shape."""
    stmt = select(ChatAnswerCache.events).where(
        ChatAnswerCache.key == key, ChatAnswerCache.expires_at > now
    )
    entry = (await session.execute(stmt)).scalar_one_or_none()
    return entry if isinstance(entry, dict) else None


async def cited_jobs(session: AsyncSession, urls: list[str]) -> list[list[Any]]:
    """`[url, id, content hash, facts hash]` of the open, canonical jobs at these URLs, in a
    stable order: the same list later means none of them closed, merged into a duplicate or
    changed, in its text or in its extracted facts."""
    if not urls:
        return []
    stmt = (
        select(Job.url, Job.id, Job.content_hash, _FACTS_HASH)
        .where(_open_at(urls))
        .order_by(Job.url, Job.id)
    )
    rows = (await session.execute(stmt)).all()
    return [[url, job_id, digest.hex(), facts] for url, job_id, digest, facts in rows]


async def open_jobs_at(session: AsyncSession, urls: list[str]) -> list[tuple[str, str, str]]:
    """`(url, title, company)` of the open, canonical jobs at these URLs, in the order of
    `cited_jobs`."""
    if not urls:
        return []
    stmt = select(Job.url, Job.title, Job.company).where(_open_at(urls)).order_by(Job.url, Job.id)
    rows = (await session.execute(stmt)).all()
    return [(url, title, company) for url, title, company in rows]


def _open_at(urls: list[str]) -> ColumnElement[bool]:
    """The jobs an answer may link, the condition of the `job_open_url` index."""
    return and_(Job.url.in_(urls), Job.status == "open", Job.canonical_job_id.is_(None))


async def store_answer(
    session: AsyncSession,
    key: bytes,
    cv_id: uuid.UUID | None,
    entry: dict[str, Any],
    expires_at: datetime,
) -> None:
    values = {"key": key, "cv_id": cv_id, "events": entry, "expires_at": expires_at}
    stmt = insert(ChatAnswerCache).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=["key"],
        set_={"events": stmt.excluded.events, "expires_at": stmt.excluded.expires_at},
    )
    await session.execute(stmt)


async def delete_answer(session: AsyncSession, key: bytes) -> None:
    await session.execute(delete(ChatAnswerCache).where(ChatAnswerCache.key == key))


async def delete_expired(session: AsyncSession, now: datetime) -> int:
    answers = await affected_rows(
        session, delete(ChatAnswerCache).where(ChatAnswerCache.expires_at <= now)
    )
    windows = await affected_rows(session, delete(RateLimit).where(RateLimit.expires_at <= now))
    states = await affected_rows(
        session, delete(UsedLoginState).where(UsedLoginState.expires_at <= now)
    )
    return answers + windows + states
