import asyncio
import secrets
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from jobmatcher import metrics
from jobmatcher.api.errors import ErrorOut
from jobmatcher.api.routes.health import Readiness, get_readiness
from jobmatcher.config import Settings, get_settings
from jobmatcher.db.session import get_sessionmaker
from jobmatcher.domain import RawPosting, SourceCrawled
from jobmatcher.errors import IngestUnavailable, PostingRejected, Unauthenticated
from jobmatcher.ingest.contract import RETRY_AFTER_S, require_supported_version
from jobmatcher.ingest.indexer import Indexer
from jobmatcher.ingest.listing_sync import sync_listing
from jobmatcher.ingest.pipeline import get_indexer
from jobmatcher.logs import get_logger
from jobmatcher.search.embeddings import get_embedder

log = get_logger(__name__)


MIN_TOKEN_CHARS = 32


def check_ingest_token(settings: Settings) -> None:
    """Run at startup, like the SESSION_SECRET check: no deployment without a real token."""
    token = settings.ingest_token.get_secret_value()
    if token and len(token) < MIN_TOKEN_CHARS:
        raise ValueError(f"INGEST_TOKEN must be at least {MIN_TOKEN_CHARS} characters")
    if token:
        return
    if not settings.auth_insecure_dev:
        raise ValueError(
            "INGEST_TOKEN is not set; generate one with "
            "`python -c 'import secrets; print(secrets.token_urlsafe(32))'` and give job-ingestor "
            "the same value, or set AUTH_INSECURE_DEV=true for local development"
        )
    log.warning("INGEST_TOKEN is not set: /ingest/* accepts calls without a token")


def require_ingest_token(x_ingest_token: Annotated[str | None, Header()] = None) -> None:
    expected = get_settings().ingest_token.get_secret_value()
    if not expected:
        return
    if x_ingest_token is None or not secrets.compare_digest(
        x_ingest_token.encode(), expected.encode()
    ):
        raise Unauthenticated("invalid ingest token")


class EmbedderWarmup:
    """Loads the embedding model once, off the event loop. Until it has loaded, the ready probe
    answers 503, so the repeater holds events instead of spending their retries on a cold
    start; a failed load is tried again by the next probe."""

    def __init__(
        self, load: Callable[[], object] = get_embedder, wait_s: float | None = None
    ) -> None:
        self.load = load
        self.wait_s = get_settings().embedder_wait_s if wait_s is None else wait_s
        self._loading: asyncio.Task[object] | None = None

    async def loaded(self) -> bool:
        if self._loading is None:
            self._loading = asyncio.create_task(asyncio.to_thread(self.load))
        task = self._loading
        if not task.done():
            await asyncio.wait({task}, timeout=self.wait_s)
        if not task.done():
            return False
        error = None if task.cancelled() else task.exception()
        if task.cancelled() or error is not None:
            log.warning("embedding model failed to load", exc_info=error)
            self._loading = None
            return False
        return True


@lru_cache
def get_embedder_warmup() -> EmbedderWarmup:
    return EmbedderWarmup()


_RETRY_AFTER_HEADER = {
    "Retry-After": {
        "description": "Seconds to wait before trying again",
        "schema": {"type": "integer"},
    }
}
INGEST_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorOut, "description": "`X-Ingest-Token` is missing or wrong"},
    503: {
        "model": ErrorOut,
        "description": "Cannot take events now (`ingest_unavailable`): hold them and retry",
        "headers": _RETRY_AFTER_HEADER,
    },
}
_MALFORMED: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorOut, "description": "A body that can never be accepted"}
}
_UNSTORABLE: dict[int | str, dict[str, Any]] = {
    422: {
        "model": ErrorOut,
        "description": "A body that can never be accepted: invalid (`validation_error`) or "
        "refused by the database for its content (`posting_rejected`); do not retry it",
    }
}

router = APIRouter(
    prefix="/ingest",
    tags=["ingest"],
    dependencies=[Depends(require_ingest_token)],
    responses=INGEST_RESPONSES,
)
IndexerDep = Annotated[Indexer, Depends(get_indexer)]


class IngestedPosting(BaseModel):
    job_id: int
    changed: bool


class SyncedListing(BaseModel):
    reopened: int
    closed: int


class IngestReady(BaseModel):
    database: str
    embedder: str


@router.get("/ready")
async def ingest_ready(
    readiness: Annotated[Readiness, Depends(get_readiness)],
    warmup: Annotated[EmbedderWarmup, Depends(get_embedder_warmup)],
) -> IngestReady:
    """The repeater's probe: 200 once the database answers and the embedding model is loaded.
    Neither the LLM budget nor the broker matters, as indexing works without both."""
    embedder_loaded = await warmup.loaded()
    if (await readiness.checks())["database"] != "ok":
        raise IngestUnavailable("database unavailable", RETRY_AFTER_S)
    if not embedder_loaded:
        raise IngestUnavailable("embedding model not loaded yet", RETRY_AFTER_S)
    return IngestReady(database="ok", embedder="ok")


async def supported_posting(request: Request) -> None:
    # A dependency, so that it answers before FastAPI reports the body's validation errors.
    try:
        require_supported_version(await request.body())
    except IngestUnavailable:
        metrics.recorder.ingest_message("retry")
        raise


@router.post("/postings", responses=_UNSTORABLE, dependencies=[Depends(supported_posting)])
async def ingest_posting(posting: RawPosting, indexer: IndexerDep) -> IngestedPosting:
    try:
        result = await indexer.index(posting)
    except PostingRejected:
        log.warning("%s/%s cannot be stored", posting.company, posting.external_id, exc_info=True)
        metrics.recorder.ingest_message("rejected")
        raise
    except Exception as exc:  # noqa: BLE001 - boundary: any other failure is a 503 to retry
        # The cause stays in the log; the response says only that a retry may succeed.
        log.exception("indexing %s/%s failed", posting.company, posting.external_id)
        metrics.recorder.ingest_message("retry")
        raise IngestUnavailable("indexing failed, retry later", RETRY_AFTER_S) from exc
    metrics.recorder.ingest_message("ok")
    log.info(
        "indexed %s/%s job_id=%s changed=%s",
        posting.company,
        posting.external_id,
        result.job_id,
        result.changed,
    )
    return IngestedPosting(job_id=result.job_id, changed=result.changed)


_LISTING_BODY = {
    "requestBody": {
        "required": True,
        "description": "A `source.crawled` event, plain or with `Content-Encoding: gzip`",
        "content": {"application/json": {"schema": SourceCrawled.model_json_schema()}},
    }
}


@router.post("/listings", responses=_MALFORMED, openapi_extra=_LISTING_BODY)
async def ingest_listing(request: Request) -> SyncedListing:
    """Reopens and marks seen the listed jobs. A complete listing closes the source's jobs that
    no scope lists any more; one crawled before the scope's last applied listing is ignored
    (200, nothing changed)."""
    body = await request.body()
    try:
        result = await sync_listing(
            get_sessionmaker(), body, request.headers.get("content-encoding")
        )
    except (SQLAlchemyError, OSError) as exc:
        log.exception("listing sync failed")
        raise IngestUnavailable("listing sync failed, retry later", RETRY_AFTER_S) from exc
    if result is None:
        raise HTTPException(status_code=422, detail="malformed source.crawled event")
    return SyncedListing(reopened=result.reopened, closed=result.closed)
