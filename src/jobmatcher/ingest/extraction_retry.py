from datetime import timedelta

from sqlalchemy import ColumnElement, Update, and_, case, func, or_, update

from jobmatcher import metrics
from jobmatcher.config import get_settings
from jobmatcher.db.models import Job
from jobmatcher.domain import ExtractionStatus
from jobmatcher.logs import get_logger

log = get_logger(__name__)

RETRYABLE: tuple[ExtractionStatus, ...] = ("fallback", "batch_failed")


def retry_due(max_attempts: int) -> ColumnElement[bool]:
    """Failed jobs whose wait has passed and that have attempts left."""
    return and_(
        Job.extraction_status.in_(RETRYABLE),
        Job.extraction_attempts < max_attempts,
        or_(Job.extraction_retry_at.is_(None), Job.extraction_retry_at <= func.now()),
    )


def record_failure(
    job_id: int, content_hash: bytes, status: ExtractionStatus | None = None
) -> Update:
    """Counts a failed attempt and schedules the next; returns the new count, or no row when
    the job's content changed meanwhile."""
    # After the n-th failed LLM extraction of a job's current content the job waits
    # EXTRACTION_RETRY_DELAYS_H[n - 1] (the last delay repeats) and is retried until
    # EXTRACTION_MAX_ATTEMPTS failures; then it keeps its heuristic facts until its content
    # changes, which resets the count.
    delays = [timedelta(hours=h) for h in get_settings().extraction_retry_delays_h]
    failures = Job.extraction_attempts + 1
    delay = case(
        *((failures == n, d) for n, d in enumerate(delays[:-1], start=1)),
        else_=delays[-1],
    )
    values: dict[str, object] = {
        "extraction_attempts": failures,
        "extraction_retry_at": func.now() + delay,
    }
    if status is not None:
        values["extraction_status"] = status
    return (
        update(Job)
        .where(Job.id == job_id, Job.content_hash == content_hash)
        .values(**values)
        .returning(Job.extraction_attempts)
    )


def note_failure(job_id: int, attempts: int, max_attempts: int) -> None:
    if attempts < max_attempts:
        log.info("job %s extraction failed %d times, retrying later", job_id, attempts)
        return
    log.warning(
        "extraction_retries_exhausted job=%s attempts=%d",
        job_id,
        attempts,
        extra={"event": "extraction_retries_exhausted", "job_id": job_id, "attempts": attempts},
    )
    metrics.recorder.extraction_exhausted()
