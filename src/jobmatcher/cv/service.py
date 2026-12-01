import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.config import get_settings
from jobmatcher.cv.profile import (
    CvExtractor,
    CvProfile,
    ProfileEdits,
    build_profile,
    edits_summary,
    sanitized,
)
from jobmatcher.db.models import Cv
from jobmatcher.db.repository import cv_expires_at
from jobmatcher.db.session import affected_rows
from jobmatcher.db.users import hold_owner
from jobmatcher.errors import NotFound, Unauthenticated


@dataclass(frozen=True, slots=True)
class StoredCv:
    cv_id: uuid.UUID
    profile: CvProfile
    expires_at: datetime


async def create_cv(
    session: AsyncSession,
    text: str,
    owner_id: str,
    extractor: CvExtractor | None = None,
) -> StoredCv:
    profile = await build_profile(text, extractor=extractor)
    # The account may have been deleted while the CV was read.
    if not await hold_owner(session, owner_id):
        raise Unauthenticated("the account no longer exists")
    statement = (
        insert(Cv)
        .values(owner_id=owner_id, raw_text=text, profile=profile.model_dump())
        .returning(Cv.id, cv_expires_at(get_settings().cv_lifetime()))
    )
    cv_id, expires_at = (await session.execute(statement)).tuples().one()
    await session.commit()
    return StoredCv(cv_id, profile, expires_at)


async def owned_cv(session: AsyncSession, cv_id: uuid.UUID, owner_id: str) -> Cv:
    """Someone else's CV is reported exactly like a missing one, so ids reveal nothing. Rows
    from before owners were recorded have none and belong to nobody."""
    cv = await session.get(Cv, cv_id)
    if cv is None or cv.owner_id is None or cv.owner_id != owner_id:
        raise NotFound("cv", cv_id)
    return cv


@dataclass(frozen=True, slots=True)
class TurnProfile:
    """What the agent reads about the user before their question, each a JSON object or empty:
    the profile of the CV the question names, and what the user edited in their profile."""

    cv: str
    edits: str


async def turn_profile(
    session: AsyncSession, cv_id: uuid.UUID | None, owner_id: str, edits: ProfileEdits
) -> TurnProfile:
    profile = None
    if cv_id is not None:
        cv = await owned_cv(session, cv_id, owner_id)
        profile = sanitized(CvProfile.model_validate(cv.profile))
    summary = "" if profile is None else json.dumps(profile.model_dump(), ensure_ascii=False)
    return TurnProfile(summary, edits_summary(edits, profile))


async def delete_cv(session: AsyncSession, cv_id: uuid.UUID, owner_id: str) -> None:
    """Like `owned_cv`, a CV of someone else or of nobody is reported as missing."""
    statement = delete(Cv).where(Cv.id == cv_id, Cv.owner_id == owner_id)
    if not await affected_rows(session, statement):
        raise NotFound("cv", cv_id)
    await session.commit()


LISTED_CVS = 100


async def list_cvs(session: AsyncSession, owner_id: str) -> Sequence[tuple[Cv, datetime]]:
    """The owner's CVs, newest first, each with when retention deletes it; retention also keeps
    the list short."""
    statement = (
        select(Cv, cv_expires_at(get_settings().cv_lifetime()))
        .where(Cv.owner_id == owner_id)
        .order_by(Cv.created_at.desc())
        .limit(LISTED_CVS)
    )
    return (await session.execute(statement)).tuples().all()
