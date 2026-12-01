import re
from collections.abc import Mapping
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from jobmatcher import metrics
from jobmatcher.api.auth import ISSUED_COOKIE
from jobmatcher.api.errors import error_response, internal_error
from jobmatcher.api.methods import UNSAFE_METHODS
from jobmatcher.logs import get_logger
from jobmatcher.observability import Stopwatch, new_request_id, request_id_var

log = get_logger("jobmatcher.access")

HEADER = "x-request-id"
_VALID_ID = re.compile(r"^[\w.-]{1,64}$")


class RequestIdMiddleware:
    """Tags every request with an id (the caller's X-Request-ID if sane, else a new one), puts
    it in the log context and the response headers, and logs one access line per request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope["headers"]).get(HEADER.encode(), b"").decode("latin-1")
        request_id = incoming if _VALID_ID.match(incoming) else new_request_id()
        request_id_var.set(request_id)
        watch = Stopwatch()
        status = 500

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", [])
                message["headers"].append((HEADER.encode(), request_id.encode()))
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            log.info(
                "%s %s %d %dms",
                scope["method"],
                scope["path"],
                status,
                watch.elapsed_s * 1000,
                extra={
                    "event": "http_request",
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "duration_ms": round(watch.elapsed_s * 1000),
                },
            )


class UnhandledErrorMiddleware:
    """Turns an unexpected exception into the 500 error body inside the middleware stack, so
    the response still gets the request id, security headers and session cookie; Starlette's
    own handler for `Exception` runs outside every middleware."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def send_tracking(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_tracking)
        except Exception as exc:  # noqa: BLE001 - the HTTP boundary: anything else is a bare 500
            if started:
                raise
            await internal_error(exc)(scope, receive, send)


class SessionCookieMiddleware:
    """Sends the Set-Cookie header for a session that `SessionAuth` issued during the request,
    on every response including error responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state: dict[str, Any] = scope.setdefault("state", {})

        async def send_with_cookie(message: Message) -> None:
            cookies = state.get(ISSUED_COOKIE)
            if message["type"] == "http.response.start" and isinstance(cookies, list):
                headers = message.setdefault("headers", [])
                headers.extend((b"set-cookie", str(c).encode("latin-1")) for c in cookies)
            await send(message)

        await self.app(scope, receive, send_with_cookie)


# The page sets its own CSP; JSON responses get one that allows nothing. /docs loads Swagger
# UI from a CDN and keeps FastAPI's defaults, in development only.
API_CSP = "default-src 'none'; frame-ancestors 'none'"
NO_CSP_PATHS = ("/docs", "/redoc")


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp, no_csp_paths: tuple[str, ...] = ()) -> None:
        self.app = app
        self.no_csp_paths = no_csp_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with_csp = not str(scope["path"]).startswith(self.no_csp_paths)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                present = {name.lower() for name, _ in headers}
                headers.extend(h for h in _security_headers(with_csp) if h[0] not in present)
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _security_headers(with_csp: bool) -> list[tuple[bytes, bytes]]:
    headers = [
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"no-referrer"),
        (b"x-frame-options", b"DENY"),
    ]
    if with_csp:
        headers.append((b"content-security-policy", API_CSP.encode()))
    return headers


class BodyLimitMiddleware:
    """Refuses a request body over `max_bytes` with 413 before anything parses it: by its
    Content-Length, or while reading a chunked body, which is buffered (at most `max_bytes`)
    and replayed to the app."""

    def __init__(
        self, app: ASGIApp, max_bytes: int, path_limits: Mapping[str, int] | None = None
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        # Path prefix -> its own limit, e.g. the ingest API, whose callers are trusted services.
        self.path_limits = dict(path_limits or {})

    def limit_for(self, path: str) -> int:
        for prefix, limit in self.path_limits.items():
            if path.startswith(prefix):
                return limit
        return self.max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in UNSAFE_METHODS:
            await self.app(scope, receive, send)
            return
        max_bytes = self.limit_for(scope["path"])
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > max_bytes:
            await self._refuse(scope, receive, send, max_bytes)
            return
        body = await self._read(receive, max_bytes)
        if body is None:
            await self._refuse(scope, receive, send, max_bytes)
            return
        await self.app(scope, _replay(body, receive), send)

    async def _read(self, receive: Receive, max_bytes: int) -> bytes | None:
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return b"".join(chunks)
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > max_bytes:
                return None
            chunks.append(chunk)
            if not message.get("more_body", False):
                return b"".join(chunks)

    async def _refuse(self, scope: Scope, receive: Receive, send: Send, max_bytes: int) -> None:
        metrics.recorder.rejected("body_too_large")
        detail = f"request body exceeds {max_bytes} bytes"
        response = error_response(413, "payload_too_large", detail)
        await response(scope, receive, send)


# job-matcher-web's nginx sets X-Forwarded-For on everything it proxies; other proxies may use
# the standard header or X-Real-IP instead.
PROXY_HEADERS = frozenset({b"x-forwarded-for", b"forwarded", b"x-real-ip"})


class DirectOnlyMiddleware:
    """Answers 404, before the body is read, to a request for one of `prefixes` that came
    through a proxy: the ingest API is for job-ingestor's repeater, which calls the API
    directly on the shared network, never for a browser."""

    def __init__(self, app: ASGIApp, prefixes: tuple[str, ...]) -> None:
        self.app = app
        self.prefixes = prefixes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not str(scope["path"]).startswith(self.prefixes):
            await self.app(scope, receive, send)
            return
        if any(name.lower() in PROXY_HEADERS for name, _ in scope["headers"]):
            metrics.recorder.rejected("proxied_internal")
            await error_response(404, "not_found", "Not Found")(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _replay(body: bytes, receive: Receive) -> Receive:
    sent = False

    async def replay() -> Message:
        nonlocal sent
        if sent:
            return await receive()
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return replay
