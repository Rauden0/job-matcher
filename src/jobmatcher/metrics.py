import hmac
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from jobmatcher import config
from jobmatcher.logs import get_logger
from jobmatcher.observability import Stopwatch

log = get_logger(__name__)

PATH = "/metrics"
UNMATCHED_ROUTE = "<unmatched>"
OTHER_METHOD = "OTHER"
_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
_LOOPBACK = frozenset({"127.0.0.1", "::1"})
_HTTP_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0)
_LLM_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0)


class _Inc(Protocol):
    def inc(self, amount: float = 1) -> None: ...


class _Observe(Protocol):
    def observe(self, amount: float) -> None: ...


class _SetNow(Protocol):
    def set_to_current_time(self) -> None: ...


class _SetFunction(Protocol):
    def set_function(self, f: Callable[[], float]) -> None: ...


class _Labeled[T](Protocol):
    def labels(self, *labelvalues: str) -> T: ...


class Recorder:
    """The no-op recorder used when prometheus_client is not installed."""

    enabled = False

    def http_request(
        self, method: str, route: str, status: int, duration_s: float, first_byte_s: float | None
    ) -> None:
        pass

    def chat_turn(self, outcome: str) -> None:
        pass

    def llm_call(
        self,
        *,
        provider: str,
        model: str,
        purpose: str,
        outcome: str,
        duration_s: float,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> None:
        pass

    def llm_batch_result(self, *, purpose: str, model: str, cost_usd: float) -> None:
        """Spend that arrives without a call of its own: one result of a message batch."""

    def ingest_message(self, outcome: str) -> None:
        pass

    def cache_lookup(self, cache: str, hit: bool, *, stale: bool = False) -> None:
        pass

    def cache_size(
        self, cache: str, entries: Callable[[], int], size_bytes: Callable[[], int] | None = None
    ) -> None:
        pass

    def rejected(self, reason: str) -> None:
        pass

    def cv_extract_slots(self, busy: Callable[[], int]) -> None:
        pass

    def outbox_published(self, published: int) -> None:
        pass

    def outbox_oldest(self, created_at: datetime | None) -> None:
        pass

    def extraction_exhausted(self) -> None:
        pass

    def retention_succeeded(self) -> None:
        pass

    def render(self) -> tuple[bytes, str]:
        return b"", "text/plain"

    def serve(self, port: int) -> None:
        pass


class _Prometheus(Recorder):
    enabled = True

    def __init__(self) -> None:
        import prometheus_client as prom

        self._prom = prom
        self._http_duration: _Labeled[_Observe] = prom.Histogram(
            "jobmatcher_http_request_duration_seconds",
            "HTTP request duration until the last body byte (an SSE stream until it ends)",
            ["method", "route", "status"],
            buckets=_HTTP_BUCKETS,
        )
        self._http_first_byte: _Labeled[_Observe] = prom.Histogram(
            "jobmatcher_http_first_byte_seconds",
            "Time to the first body byte (for /chat: the first SSE event)",
            ["method", "route"],
            buckets=_HTTP_BUCKETS,
        )
        self._chat_turns: _Labeled[_Inc] = prom.Counter(
            "jobmatcher_chat_turns", "Chat turns by outcome", ["outcome"]
        )
        self._llm_calls: _Labeled[_Inc] = prom.Counter(
            "jobmatcher_llm_calls", "LLM calls", ["purpose", "model", "provider", "outcome"]
        )
        self._llm_duration: _Labeled[_Observe] = prom.Histogram(
            "jobmatcher_llm_call_duration_seconds",
            "LLM call duration, budget check and ledger write included",
            ["purpose", "model"],
            buckets=_LLM_BUCKETS,
        )
        self._llm_tokens: _Labeled[_Inc] = prom.Counter(
            "jobmatcher_llm_tokens",
            "LLM tokens; input includes cache_read and cache_write, which are also counted alone",
            ["purpose", "model", "kind"],
        )
        self._llm_cost: _Labeled[_Inc] = prom.Counter(
            "jobmatcher_llm_cost_usd", "LLM cost at list prices", ["purpose", "model"]
        )
        self._ingest: _Labeled[_Inc] = prom.Counter(
            "jobmatcher_ingest_messages",
            "Postings posted to /ingest/postings by outcome",
            ["outcome"],
        )
        self._cache: _Labeled[_Inc] = prom.Counter(
            "jobmatcher_cache_lookups",
            "Cache lookups by cache and result (hit, miss, stale: found but no longer valid)",
            ["cache", "result"],
        )
        self._cache_entries: _Labeled[_SetFunction] = prom.Gauge(
            "jobmatcher_cache_entries", "Entries in an in-process cache", ["cache"]
        )
        self._cache_bytes: _Labeled[_SetFunction] = prom.Gauge(
            "jobmatcher_cache_bytes", "Approximate memory held by an in-process cache", ["cache"]
        )
        self._rejected: _Labeled[_Inc] = prom.Counter(
            "jobmatcher_rejected_requests", "Requests refused by an abuse guard", ["reason"]
        )
        self._cv_extract_busy: _SetFunction = prom.Gauge(
            "jobmatcher_cv_extract_slots_busy",
            "CV file reader processes busy with an upload (CV_MAX_CONCURRENT_EXTRACTIONS in all)",
        )
        self._outbox_published: _Inc = prom.Counter(
            "jobmatcher_outbox_published", "Outbox rows published to RabbitMQ"
        )
        self._outbox_oldest: datetime | None = None
        outbox_lag: _SetFunction = prom.Gauge(
            "jobmatcher_outbox_lag_seconds",
            "Age of the oldest unpublished outbox row the relay last saw (0 when empty)",
        )
        outbox_lag.set_function(self._outbox_lag_s)
        self._retention_last_success: _SetNow = prom.Gauge(
            "jobmatcher_retention_last_success_timestamp_seconds",
            "Unix time of the retention process's last successful purge (0 before the first)",
        )
        self._extraction_exhausted: _Inc = prom.Counter(
            "jobmatcher_extraction_retries_exhausted",
            "Jobs whose LLM extraction failed EXTRACTION_MAX_ATTEMPTS times; they keep heuristics",
        )

    def http_request(
        self, method: str, route: str, status: int, duration_s: float, first_byte_s: float | None
    ) -> None:
        self._http_duration.labels(method, route, str(status)).observe(duration_s)
        if first_byte_s is not None:
            self._http_first_byte.labels(method, route).observe(first_byte_s)

    def chat_turn(self, outcome: str) -> None:
        self._chat_turns.labels(outcome).inc()

    def llm_call(
        self,
        *,
        provider: str,
        model: str,
        purpose: str,
        outcome: str,
        duration_s: float,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> None:
        self._llm_calls.labels(purpose, model, provider, outcome).inc()
        self._llm_duration.labels(purpose, model).observe(duration_s)
        self._llm_tokens.labels(purpose, model, "input").inc(input_tokens)
        self._llm_tokens.labels(purpose, model, "output").inc(output_tokens)
        self._llm_tokens.labels(purpose, model, "cache_read").inc(cache_read_tokens)
        self._llm_tokens.labels(purpose, model, "cache_write").inc(cache_write_tokens)
        self._llm_cost.labels(purpose, model).inc(cost_usd)

    def llm_batch_result(self, *, purpose: str, model: str, cost_usd: float) -> None:
        self._llm_cost.labels(purpose, model).inc(cost_usd)

    def ingest_message(self, outcome: str) -> None:
        self._ingest.labels(outcome).inc()

    def cache_lookup(self, cache: str, hit: bool, *, stale: bool = False) -> None:
        result = "stale" if stale else "hit" if hit else "miss"
        self._cache.labels(cache, result).inc()

    def cache_size(
        self, cache: str, entries: Callable[[], int], size_bytes: Callable[[], int] | None = None
    ) -> None:
        """Read at scrape time; a later cache under the same name replaces the earlier one."""
        self._cache_entries.labels(cache).set_function(entries)
        if size_bytes is not None:
            self._cache_bytes.labels(cache).set_function(size_bytes)

    def rejected(self, reason: str) -> None:
        self._rejected.labels(reason).inc()

    def cv_extract_slots(self, busy: Callable[[], int]) -> None:
        """Read at scrape time; a later reader pool replaces the earlier one."""
        self._cv_extract_busy.set_function(busy)

    def outbox_published(self, published: int) -> None:
        self._outbox_published.inc(published)

    def outbox_oldest(self, created_at: datetime | None) -> None:
        self._outbox_oldest = created_at

    def _outbox_lag_s(self) -> float:
        """Read at scrape time, so the lag keeps growing while nothing gets published."""
        oldest = self._outbox_oldest
        return 0.0 if oldest is None else _age_s(oldest)

    def extraction_exhausted(self) -> None:
        self._extraction_exhausted.inc()

    def retention_succeeded(self) -> None:
        self._retention_last_success.set_to_current_time()

    def render(self) -> tuple[bytes, str]:
        return self._prom.generate_latest(), self._prom.CONTENT_TYPE_LATEST

    def serve(self, port: int) -> None:
        self._prom.start_http_server(port)


def _age_s(created_at: datetime) -> float:
    return max(0.0, (datetime.now(UTC) - created_at).total_seconds())


def _build() -> Recorder:
    try:
        return _Prometheus()
    except ImportError:
        return Recorder()


recorder = _build()


def serve_from_env() -> None:
    """Starts a scrape endpoint on METRICS_PORT for processes without an HTTP server."""
    port = config.get_settings().metrics_port
    if not port or not recorder.enabled:
        return
    recorder.serve(port)
    log.info("metrics on :%s%s", port, PATH)


def instrument(app: FastAPI) -> None:
    """Adds the request metrics middleware and `/metrics` when prometheus_client is installed."""
    if not recorder.enabled:
        return
    app.add_middleware(MetricsMiddleware)
    app.add_route(PATH, metrics_endpoint, include_in_schema=False)


async def metrics_endpoint(request: Request) -> Response:
    if not _may_scrape(request):
        return Response(status_code=404)
    body, content_type = recorder.render()
    return Response(body, media_type=content_type)


def _may_scrape(request: Request) -> bool:
    token = config.get_settings().metrics_token.get_secret_value()
    if token:
        sent = request.headers.get("authorization", "").removeprefix("Bearer ")
        if hmac.compare_digest(sent.encode(), token.encode()):
            return True
    # A proxy on the same host connects from loopback too, but adds X-Forwarded-For.
    host = request.client.host if request.client else ""
    return host in _LOOPBACK and "x-forwarded-for" not in request.headers


class MetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        watch = Stopwatch()
        status = 500
        first_byte_s: float | None = None

        async def observe(message: Message) -> None:
            nonlocal status, first_byte_s
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body" and first_byte_s is None:
                if message.get("body"):
                    first_byte_s = watch.elapsed_s
            await send(message)

        try:
            await self.app(scope, receive, observe)
        finally:
            recorder.http_request(
                method_of(scope), route_of(scope), status, watch.elapsed_s, first_byte_s
            )


def method_of(scope: Scope) -> str:
    method = scope["method"]
    return method if method in _METHODS else OTHER_METHOD


def route_of(scope: Scope) -> str:
    route = scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else UNMATCHED_ROUTE
