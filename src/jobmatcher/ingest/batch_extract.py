import argparse
import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Delete, delete, insert, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher import metrics
from jobmatcher.budget.guard import BudgetGuard, BudgetPolicy
from jobmatcher.budget.ledger import UsageLedger, utc_now
from jobmatcher.budget.pricing import TokenUsage, cost_usd
from jobmatcher.config import Settings, get_settings
from jobmatcher.db.models import ExtractionBatchJob, Job
from jobmatcher.db.repository import bump_index_version
from jobmatcher.db.session import get_sessionmaker
from jobmatcher.domain import JobFacts
from jobmatcher.errors import BudgetExceeded, LLMError
from jobmatcher.ingest.extraction import (
    COMPACT_SCHEMA,
    EXTRACTION_MAX_TOKENS,
    EXTRACTION_SYSTEM,
    extraction_prompt,
    parse_compact,
)
from jobmatcher.ingest.extraction_retry import note_failure, record_failure, retry_due
from jobmatcher.ingest.job_profile import EmbeddedProfile, embed_profile, write_llm_facts
from jobmatcher.llm import (
    anthropic_error,
    anthropic_sdk,
    no_thinking,
    require_priced_models,
    usage_of,
)
from jobmatcher.logs import get_logger, logging_scope
from jobmatcher.search.embeddings import Embedder, get_embedder

log = get_logger(__name__)

CUSTOM_ID_PREFIX = "job-"
# Without recent batch usage to average, a job is priced at a long posting and a full answer.
ASSUMED_INPUT_TOKENS = 3000
COST_HISTORY = timedelta(days=30)


@dataclass(frozen=True, slots=True)
class PendingJob:
    id: int
    title: str
    location: str | None
    description: str
    content_hash: bytes


@dataclass(frozen=True, slots=True)
class InFlight:
    """A submitted batch and the content hash of each job whose result is not applied yet."""

    id: str
    model: str
    hashes: dict[int, bytes]


@dataclass(frozen=True, slots=True)
class BatchOutcome:
    job_id: int
    facts: JobFacts | None


def batch_request(job: PendingJob, model: str, effort: str) -> dict[str, Any]:
    return {
        "custom_id": f"{CUSTOM_ID_PREFIX}{job.id}",
        "params": {
            "model": model,
            "max_tokens": EXTRACTION_MAX_TOKENS,
            "system": EXTRACTION_SYSTEM,
            **no_thinking(model, effort),
            "output_config": {
                "effort": effort,
                "format": {"type": "json_schema", "schema": COMPACT_SCHEMA},
            },
            "messages": [
                {
                    "role": "user",
                    "content": extraction_prompt(job.title, job.location, job.description),
                }
            ],
        },
    }


def affordable(limit: int, headroom_usd: float, cost_per_job_usd: float) -> int:
    if cost_per_job_usd <= 0:
        return limit
    return min(limit, int(headroom_usd // cost_per_job_usd))


def job_id_of(custom_id: str) -> int:
    return int(custom_id.removeprefix(CUSTOM_ID_PREFIX))


def outcome_of(result: Any) -> BatchOutcome:
    job_id = job_id_of(result.custom_id)
    if result.result.type != "succeeded":
        return BatchOutcome(job_id, None)
    text = "".join(b.text for b in result.result.message.content if b.type == "text")
    try:
        return BatchOutcome(job_id, parse_compact(text))
    except ValidationError:
        return BatchOutcome(job_id, None)


class BatchExtraction:
    def __init__(
        self,
        sdk: Any,
        sessionmaker: async_sessionmaker[AsyncSession],
        ledger: UsageLedger,
        guard: BudgetGuard,
        model: str,
        effort: str = "low",
        sdk_errors: tuple[type[Exception], ...] = (),
        max_attempts: int = 3,
        *,
        poll_interval_s: float,
        max_poll_failures: int,
        embedder: Embedder,
    ) -> None:
        self.sdk = sdk
        self.embedder = embedder
        self.sdk_errors = sdk_errors
        self.sessionmaker = sessionmaker
        self.ledger = ledger
        self.guard = guard
        self.model = model
        self.effort = effort
        self.poll_interval_s = poll_interval_s
        self.max_attempts = max_attempts
        self.max_poll_failures = max_poll_failures

    async def run(self, limit: int | None = None) -> tuple[int, int]:
        limit = limit or get_settings().extraction_batch_limit
        try:
            return await self._run(limit)
        except self.sdk_errors as exc:
            raise anthropic_error("anthropic batch", exc) from exc

    async def _run(self, limit: int) -> tuple[int, int]:
        resumed, resumed_total = await self.resume()
        headroom = await self.guard.headroom("extraction")
        per_job = await self.cost_per_job()
        budgeted = affordable(limit, headroom, per_job)
        if budgeted < limit:
            log.info(
                "batch trimmed to %d jobs: $%.2f left at about $%.4f per job",
                budgeted,
                headroom,
                per_job,
            )
        jobs = await self.pending_jobs(budgeted) if budgeted else []
        if not jobs:
            return resumed, resumed_total
        requests = [batch_request(job, self.model, self.effort) for job in jobs]
        batch = await self.sdk.messages.batches.create(requests=requests)
        log.info("submitted batch %s with %d jobs", batch.id, len(requests))
        submitted = InFlight(batch.id, self.model, {job.id: job.content_hash for job in jobs})
        await self.remember(submitted)
        applied = await self.finish(submitted)
        return resumed + applied, resumed_total + len(jobs)

    async def resume(self) -> tuple[int, int]:
        """Finishes the batches a stopped process submitted, before anything new is paid for."""
        applied = total = 0
        for batch in await self.unfinished():
            log.info("resuming batch %s with %d jobs left", batch.id, len(batch.hashes))
            total += len(batch.hashes)
            applied += await self.finish(batch)
        return applied, total

    async def finish(self, batch: InFlight) -> int:
        try:
            await self.wait(batch.id)
            applied = await self.apply(batch)
        except self.sdk_errors as exc:
            if not _not_found(exc):
                raise
            log.warning("batch %s no longer exists, its jobs are pending again", batch.id)
            applied = 0
        await self.forget(batch.id)
        return applied

    async def cost_per_job(self) -> float:
        since = utc_now() - COST_HISTORY
        average = await self.ledger.average_cost("extraction", batch=True, since=since)
        if average is not None:
            return average
        usage = TokenUsage(ASSUMED_INPUT_TOKENS, EXTRACTION_MAX_TOKENS)
        return cost_usd(self.model, usage, batch=True)

    async def pending_jobs(self, limit: int) -> list[PendingJob]:
        in_batch = select(ExtractionBatchJob.job_id).where(ExtractionBatchJob.job_id == Job.id)
        query = (
            select(Job.id, Job.title, Job.location_raw, Job.description, Job.content_hash)
            .where(
                Job.status == "open",
                or_(Job.extraction_status == "pending", retry_due(self.max_attempts)),
                ~in_batch.exists(),
            )
            .order_by(Job.id)
            .limit(limit)
        )
        async with self.sessionmaker() as session:
            rows = (await session.execute(query)).all()
        return [PendingJob(*row) for row in rows]

    async def unfinished(self) -> list[InFlight]:
        row = ExtractionBatchJob
        query = select(row.batch_id, row.model, row.job_id, row.content_hash).order_by(
            row.submitted_at, row.batch_id, row.job_id
        )
        async with self.sessionmaker() as session:
            rows = (await session.execute(query)).all()
        batches: dict[str, InFlight] = {}
        for batch_id, model, job_id, content_hash in rows:
            batch = batches.setdefault(batch_id, InFlight(batch_id, model, {}))
            batch.hashes[job_id] = content_hash
        return list(batches.values())

    async def remember(self, batch: InFlight) -> None:
        rows = [
            {"batch_id": batch.id, "job_id": job_id, "content_hash": digest, "model": batch.model}
            for job_id, digest in batch.hashes.items()
        ]
        async with self.sessionmaker() as session, session.begin():
            await session.execute(insert(ExtractionBatchJob), rows)

    async def forget(self, batch_id: str) -> None:
        stmt = delete(ExtractionBatchJob).where(ExtractionBatchJob.batch_id == batch_id)
        async with self.sessionmaker() as session, session.begin():
            await session.execute(stmt)

    async def wait(self, batch_id: str) -> None:
        # A submitted batch is paid for: a poll that fails is retried, so that a network blip
        # during the up to 24 hours of processing does not abandon it and submit the same
        # jobs again.
        failures = 0
        while failures < self.max_poll_failures:
            status = await self._status(batch_id)
            if status == "ended":
                return
            failures = failures + 1 if status is None else 0
            await asyncio.sleep(self.poll_interval_s)
        raise LLMError(
            f"batch {batch_id} could not be polled {self.max_poll_failures} times in a row"
        )

    async def _status(self, batch_id: str) -> str | None:
        try:
            batch = await self.sdk.messages.batches.retrieve(batch_id)
        except self.sdk_errors as exc:
            if _not_found(exc):
                raise
            log.warning("polling batch %s failed, retrying: %s", batch_id, exc)
            return None
        status: str = batch.processing_status
        return status

    async def apply(self, batch: InFlight) -> int:
        """New facts change what search filters match, so the index version moves once, after
        the last job, also when reading the results fails part way."""
        applied = 0
        try:
            async for result in await self.sdk.messages.batches.results(batch.id):
                applied += await self.apply_one(batch, result)
        finally:
            if applied:
                await self.bump_index_version()
        return applied

    async def bump_index_version(self) -> None:
        async with self.sessionmaker.begin() as session:
            await bump_index_version(session)

    async def apply_one(self, batch: InFlight, result: Any) -> int:
        outcome = outcome_of(result)
        content_hash = batch.hashes.get(outcome.job_id)
        if content_hash is None:
            # Applied, and its usage recorded, before the process restarted.
            return 0
        if result.result.type == "succeeded":
            usage = usage_of(result.result.message)
            await self.ledger.record(
                purpose="extraction", model=batch.model, usage=usage, batch=True
            )
            metrics.recorder.llm_batch_result(
                purpose="extraction",
                model=batch.model,
                cost_usd=cost_usd(batch.model, usage, batch=True),
            )
        if outcome.facts is None:
            await self.fail(batch.id, outcome.job_id, content_hash)
            return 0
        return await self.mark(batch.id, outcome.job_id, content_hash, outcome.facts)

    async def mark(self, batch_id: str, job_id: int, content_hash: bytes, facts: JobFacts) -> int:
        profile = await self.profile(job_id, content_hash, facts)
        async with self.sessionmaker() as session, session.begin():
            written = profile is not None and await write_llm_facts(
                session, job_id, content_hash, facts, profile
            )
            await session.execute(_applied(batch_id, job_id))
        if not written:
            log.info("job %s changed during the batch, keeping its newer facts", job_id)
            return 0
        return 1

    async def profile(
        self, job_id: int, content_hash: bytes, facts: JobFacts
    ) -> EmbeddedProfile | None:
        """The job's profile chunk for its new facts, embedded before the transaction."""
        query = select(Job.title, Job.company).where(
            Job.id == job_id, Job.content_hash == content_hash
        )
        async with self.sessionmaker() as session:
            row = (await session.execute(query)).one_or_none()
        if row is None:
            return None
        return await embed_profile(self.embedder, row.title, row.company, facts)

    async def fail(self, batch_id: str, job_id: int, content_hash: bytes) -> None:
        stmt = record_failure(job_id, content_hash, "batch_failed")
        async with self.sessionmaker() as session, session.begin():
            attempts = (await session.execute(stmt)).scalar_one_or_none()
            await session.execute(_applied(batch_id, job_id))
        if attempts is None:
            log.info("job %s changed during the batch, keeping its newer facts", job_id)
            return
        note_failure(job_id, attempts, self.max_attempts)


def _applied(batch_id: str, job_id: int) -> Delete:
    return delete(ExtractionBatchJob).where(
        ExtractionBatchJob.batch_id == batch_id, ExtractionBatchJob.job_id == job_id
    )


def _not_found(exc: Exception) -> bool:
    """The batch is gone (another workspace's key, results past their 29 days)."""
    return getattr(exc, "status_code", None) == 404


def build(settings: Settings) -> BatchExtraction:
    from anthropic import APIError

    api_key = settings.llm_api_key.get_secret_value()
    if settings.llm_provider != "anthropic" or not api_key:
        raise SystemExit("batch extraction needs LLM_PROVIDER=anthropic and LLM_API_KEY")
    require_priced_models(settings)
    sessionmaker = get_sessionmaker()
    ledger = UsageLedger(sessionmaker)
    policy = BudgetPolicy(
        settings.llm_monthly_budget_usd,
        settings.llm_extraction_budget_share,
        chat_daily_burst=settings.llm_chat_daily_burst,
    )
    return BatchExtraction(
        anthropic_sdk(
            api_key,
            settings.llm_timeout_s,
            settings.llm_max_retries,
            settings.llm_connect_timeout_s,
        ),
        sessionmaker,
        ledger,
        BudgetGuard(ledger, policy),
        settings.llm_model,
        settings.llm_effort,
        poll_interval_s=settings.extraction_batch_poll_s,
        sdk_errors=(APIError,),
        max_attempts=settings.extraction_max_attempts,
        max_poll_failures=settings.extraction_batch_max_poll_failures,
        embedder=get_embedder(),
    )


async def loop(extraction: BatchExtraction, limit: int, every_s: float | None) -> None:
    while True:
        try:
            applied, total = await extraction.run(limit)
            log.info("batch done: %d of %d jobs extracted", applied, total)
        except BudgetExceeded as exc:
            log.warning("skipping batch: %s", exc)
        except (LLMError, SQLAlchemyError, OSError) as exc:
            log.warning("batch failed: %s", exc)
        if every_s is None:
            return
        await asyncio.sleep(every_s)


def main(argv: Sequence[str] | None = None) -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=settings.extraction_batch_limit)
    parser.add_argument("--every", type=float, default=None, help="seconds between batches")
    args = parser.parse_args(argv)
    with logging_scope(settings.log_level, settings.log_format):
        if args.every is not None:
            metrics.serve_from_env()
        asyncio.run(loop(build(settings), args.limit, args.every))


if __name__ == "__main__":
    main()
