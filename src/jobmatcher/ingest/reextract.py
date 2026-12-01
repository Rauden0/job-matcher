import argparse
import asyncio
from collections.abc import Awaitable, Callable
from typing import NamedTuple

from sqlalchemy import ColumnElement, and_, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher import metrics
from jobmatcher.config import configure_tracing, get_settings
from jobmatcher.db.models import Job
from jobmatcher.db.repository import bump_index_version
from jobmatcher.db.session import get_sessionmaker
from jobmatcher.domain import JobFacts
from jobmatcher.errors import BudgetExceeded, ExtractionError, LLMError
from jobmatcher.ingest.extraction import EXTRACTION_VERSION, LLMExtractor
from jobmatcher.ingest.extraction_retry import note_failure, record_failure, retry_due
from jobmatcher.ingest.job_profile import embed_profile, write_llm_facts
from jobmatcher.llm import get_llm, require_priced_models
from jobmatcher.logs import get_logger, logging_scope
from jobmatcher.search.embeddings import get_embedder

log = get_logger(__name__)


class Run(NamedTuple):
    fixed: int
    selected: int
    # The last job tried to the end; a round starts after it, so jobs that keep failing
    # cannot fill every round.
    last_tried: int | None = None


def selection(
    include_empty: bool,
    include_outdated: bool,
    *,
    retries_only: bool = False,
    max_attempts: int = 3,
    include_pending: bool = False,
) -> ColumnElement[bool]:
    """The periodic round takes only failed jobs that are due for a retry; a manual run takes
    every job without LLM facts, also one whose automatic retries ran out. It leaves pending
    jobs to the batch, which would otherwise be paid for them a second time."""
    condition: ColumnElement[bool] = (
        retry_due(max_attempts) if retries_only else Job.extraction_status != "ok"
    )
    if include_empty:
        condition = or_(condition, Job.required_skills == [])
    if include_outdated:
        outdated = or_(
            Job.extraction_version.is_(None), Job.extraction_version < EXTRACTION_VERSION
        )
        condition = or_(condition, outdated)
    if include_pending:
        return condition
    return and_(condition, Job.extraction_status != "pending")


async def reextract(
    include_empty: bool,
    include_outdated: bool = False,
    *,
    retries_only: bool = False,
    limit: int | None = None,
    after_id: int = 0,
    include_pending: bool = False,
) -> Run:
    llm = get_llm()
    if llm is None:
        raise SystemExit("no LLM configured")
    extractor = LLMExtractor(llm)
    sessionmaker = get_sessionmaker()
    embedder = get_embedder()

    max_attempts = get_settings().extraction_max_attempts
    condition = selection(
        include_empty,
        include_outdated,
        retries_only=retries_only,
        max_attempts=max_attempts,
        include_pending=include_pending,
    )
    async with sessionmaker() as session:
        jobs = (
            await session.execute(
                select(
                    Job.id,
                    Job.title,
                    Job.company,
                    Job.location_raw,
                    Job.description,
                    Job.content_hash,
                )
                .where(Job.status == "open", Job.id > after_id, condition)
                .order_by(Job.id)
                .limit(limit)
            )
        ).all()

    fixed = 0
    last_tried: int | None = None
    for job_id, title, company, location, description, digest in jobs:
        try:
            facts: JobFacts = await extractor.extract(title, location, description)
        except BudgetExceeded as exc:
            log.warning("stopping re-extraction: %s", exc)
            break
        except (LLMError, ExtractionError) as exc:
            log.warning("job %s still failing: %s", job_id, exc)
            last_tried = job_id
            await _record_failure(sessionmaker, job_id, digest, max_attempts)
            continue
        last_tried = job_id
        profile = await embed_profile(embedder, title, company, facts)
        async with sessionmaker() as session, session.begin():
            written = await write_llm_facts(session, job_id, digest, facts, profile)
        if not written:
            log.info("job %s changed meanwhile, keeping its newer facts", job_id)
            continue
        fixed += 1
        log.info("re-extracted job %s (%d/%d)", job_id, fixed, len(jobs))
    if fixed:
        # New facts change what search filters match: one version change for the whole run.
        async with sessionmaker.begin() as session:
            await bump_index_version(session)
    return Run(fixed, len(jobs), last_tried)


async def _record_failure(
    sessionmaker: async_sessionmaker[AsyncSession],
    job_id: int,
    content_hash: bytes,
    max_attempts: int,
) -> None:
    async with sessionmaker() as session, session.begin():
        attempts = (
            await session.execute(record_failure(job_id, content_hash))
        ).scalar_one_or_none()
    if attempts is not None:
        note_failure(job_id, attempts, max_attempts)


async def every(
    every_s: float, limit: int, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
) -> None:
    after_id = 0
    while True:
        try:
            run = await reextract(False, retries_only=True, limit=limit, after_id=after_id)
            if run.selected:
                log.info("re-extracted %d of %d failed jobs", run.fixed, run.selected)
            after_id = run.last_tried if run.selected == limit and run.last_tried else 0
        except (SQLAlchemyError, OSError) as exc:
            log.warning("re-extraction round failed: %s", exc)
        await sleep(every_s)


def main() -> None:
    settings = get_settings()
    with logging_scope(settings.log_level, settings.log_format):
        configure_tracing()
        require_priced_models(settings)
        _run()


def _run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--empty", action="store_true", help="also jobs without skills")
    parser.add_argument(
        "--outdated", action="store_true", help="also jobs from an older extraction version"
    )
    parser.add_argument(
        "--pending",
        action="store_true",
        help="also jobs waiting for the batch, e.g. after leaving batch mode",
    )
    parser.add_argument(
        "--every",
        type=float,
        default=None,
        help="seconds between rounds that retry failed extractions, with backoff and a cap",
    )
    parser.add_argument("--limit", type=int, default=None, help="jobs per run or round")
    args = parser.parse_args()
    if args.every is not None:
        metrics.serve_from_env()
        asyncio.run(every(args.every, args.limit or get_settings().reextract_round_limit))
        return
    run = asyncio.run(
        reextract(args.empty, args.outdated, limit=args.limit, include_pending=args.pending)
    )
    log.info("done: %d of %d jobs re-extracted", run.fixed, run.selected)


if __name__ == "__main__":
    main()
