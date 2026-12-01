from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.cv.profile import CvProfile, compare
from jobmatcher.db.models import Cv, Job, JobChunk
from jobmatcher.domain import THIN_DESCRIPTION_CHARS
from jobmatcher.search.hybrid import HitFit, SearchHit

# Enough for a model or a result card to show the gaps; the full list is one compare away.
SUMMARY_MISSING = 6


async def job_sections(
    session: AsyncSession, job_ids: list[int]
) -> dict[tuple[int, str | None], str]:
    """The requirements and nice_to_have chunks of each job, joined per section."""
    chunks = (
        await session.execute(
            select(JobChunk.job_id, JobChunk.section, JobChunk.content)
            .where(
                JobChunk.job_id.in_(job_ids),
                JobChunk.section.in_(["requirements", "nice_to_have"]),
            )
            .order_by(JobChunk.job_id, JobChunk.ord)
        )
    ).all()
    parts: dict[tuple[int, str | None], list[str]] = {}
    for job_id, section, content in chunks:
        parts.setdefault((job_id, section), []).append(content)
    return {key: "\n".join(texts) for key, texts in parts.items()}


def compare_job(cv: Cv, job: Job, sections: dict[tuple[int, str | None], str]) -> dict[str, Any]:
    requirements = sections.get((job.id, "requirements"), "")
    nice = sections.get((job.id, "nice_to_have"), "")
    result = compare(
        CvProfile.model_validate(cv.profile),
        job.tech_stack,
        requirements or job.description,
        nice,
        job.years_required_min,
        job.remote_policy,
        job.office_city,
        required_skills=job.required_skills,
        nice_to_have_skills=job.nice_to_have_skills,
        cv_text=cv.raw_text,
    )
    out = result.model_dump()
    if len(job.description) < THIN_DESCRIPTION_CHARS:
        # Ads that redirect to an employer's JavaScript site arrive without their text.
        out["note"] = (
            "The full posting text is not available, so requirements are unknown, "
            "not absent. Tell the user to check the posting."
        )
    return out


async def fit_summaries(
    session: AsyncSession, cv: Cv, job_ids: list[int]
) -> dict[int, dict[str, Any]]:
    """Short CV fit per job: missing required skills and the years gap. Two queries for any
    number of jobs."""
    if not job_ids:
        return {}
    jobs = (await session.execute(select(Job).where(Job.id.in_(job_ids)))).scalars().all()
    sections = await job_sections(session, job_ids)

    summaries = {}
    for job in jobs:
        full = compare_job(cv, job, sections)
        summaries[job.id] = {
            "missing_required": full["missing_required"][:SUMMARY_MISSING],
            "years_gap": full["years_gap"],
            **({"note": "requirements unknown"} if "note" in full else {}),
        }
    return summaries


async def with_fit(session: AsyncSession, cv: Cv, hits: list[SearchHit]) -> list[SearchHit]:
    fits = await fit_summaries(session, cv, [h.job_id for h in hits])
    return [
        h.model_copy(update={"fit": HitFit.model_validate(fits[h.job_id])})
        if h.job_id in fits
        else h
        for h in hits
    ]
