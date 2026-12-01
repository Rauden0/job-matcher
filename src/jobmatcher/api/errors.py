from typing import Any
from urllib.parse import urlencode

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from jobmatcher import metrics
from jobmatcher.errors import (
    AuthUnavailable,
    BudgetExceeded,
    CaptchaRejected,
    CaptchaUnavailable,
    ClientLimited,
    CsrfRejected,
    CvUnreadable,
    IngestUnavailable,
    JobMatcherError,
    LLMError,
    LLMUnavailable,
    LoginFailed,
    NotFound,
    PostingRejected,
    RateLimited,
    ServerBusy,
    SessionEnded,
    Unauthenticated,
    UnsupportedFileType,
)
from jobmatcher.logs import get_logger
from jobmatcher.observability import request_id_var

log = get_logger(__name__)


class ErrorOut(BaseModel):
    detail: str
    code: str
    request_id: str | None = None
    errors: list[dict[str, Any]] | None = None


_DOMAIN_ERRORS: dict[type[JobMatcherError], tuple[int, str]] = {
    NotFound: (404, "not_found"),
    Unauthenticated: (401, "unauthenticated"),
    SessionEnded: (401, "session_ended"),
    CsrfRejected: (403, "csrf_rejected"),
    UnsupportedFileType: (415, "unsupported_file_type"),
    CvUnreadable: (422, "cv_unreadable"),
    CaptchaRejected: (403, "captcha_failed"),
    CaptchaUnavailable: (503, "captcha_unavailable"),
    AuthUnavailable: (503, "auth_unavailable"),
    ServerBusy: (503, "server_busy"),
    IngestUnavailable: (503, "ingest_unavailable"),
    PostingRejected: (422, "posting_rejected"),
    ClientLimited: (429, "rate_limited"),
    BudgetExceeded: (503, "budget_exhausted"),
    LLMUnavailable: (503, "llm_unavailable"),
    LLMError: (502, "llm_error"),
}

# Server-side failures carry provider URLs and exception reprs; those stay in the log.
_PUBLIC_DETAIL = {
    "auth_unavailable": "identity provider unavailable",
    "captcha_unavailable": "captcha verification unavailable",
    "budget_exhausted": "LLM budget exhausted, try again later",
    "llm_unavailable": "the language model is not available",
    "llm_error": "the language model call failed",
}

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorOut} for status in (401, 403, 404, 413, 415, 422, 429, 500, 502, 503)
}


def error_response(
    status: int,
    code: str,
    detail: str,
    headers: dict[str, str] | None = None,
    errors: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    body = ErrorOut(detail=detail, code=code, request_id=request_id_var.get(), errors=errors)
    return JSONResponse(body.model_dump(exclude_none=True), status_code=status, headers=headers)


def _status_and_code(exc: JobMatcherError) -> tuple[int, str]:
    for cls in type(exc).__mro__:
        if cls in _DOMAIN_ERRORS:
            return _DOMAIN_ERRORS[cls]
    return 500, "internal_error"


def _headers(exc: JobMatcherError) -> dict[str, str] | None:
    if isinstance(exc, ClientLimited | IngestUnavailable):
        return {"Retry-After": str(exc.retry_after_s)}
    if isinstance(exc, Unauthenticated):
        return {"WWW-Authenticate": "Bearer"}
    return None


async def _domain_error(_: Request, exc: Exception) -> Response:
    assert isinstance(exc, JobMatcherError)
    if isinstance(exc, LoginFailed):
        # The browser is mid-navigation through the sign-in; the page shows the code.
        log.info("login_failed code=%s: %s", exc.code, exc, extra={"event": "login_failed"})
        return RedirectResponse(f"/?{urlencode({'login_error': exc.code})}", status_code=302)
    status, code = _status_and_code(exc)
    if isinstance(exc, ClientLimited):
        metrics.recorder.rejected(exc.kind if isinstance(exc, RateLimited) else code)
    elif isinstance(exc, CaptchaRejected):
        metrics.recorder.rejected("captcha")
    headers = _headers(exc)
    detail = _PUBLIC_DETAIL.get(code, str(exc))
    if status >= 500:
        log.warning("%s: %s", code, exc)
    return error_response(status, code, detail, headers)


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = "not_found" if exc.status_code == 404 else f"http_{exc.status_code}"
    return error_response(exc.status_code, code, str(exc.detail), dict(exc.headers or {}))


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = [
        {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
        for e in exc.errors()
    ]
    first = errors[0] if errors else {"loc": [], "msg": "invalid request"}
    detail = f"{'.'.join(str(p) for p in first['loc'])}: {first['msg']}".lstrip(": ")
    return error_response(422, "validation_error", detail, errors=errors)


def internal_error(exc: BaseException) -> JSONResponse:
    log.error("unhandled error", exc_info=exc)
    return error_response(500, "internal_error", "internal server error")


async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
    return internal_error(exc)


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(JobMatcherError, _domain_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(Exception, _unhandled)
