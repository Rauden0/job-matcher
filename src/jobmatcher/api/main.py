import base64
import hashlib
import importlib
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse

from jobmatcher import metrics
from jobmatcher.api.captcha import ORIGIN as CAPTCHA_ORIGIN
from jobmatcher.api.deps import check_forwarded_allow_ips, get_authenticator
from jobmatcher.api.errors import install_error_handlers
from jobmatcher.api.middleware import (
    NO_CSP_PATHS,
    BodyLimitMiddleware,
    DirectOnlyMiddleware,
    RequestIdMiddleware,
    SecurityHeadersMiddleware,
    SessionCookieMiddleware,
    UnhandledErrorMiddleware,
)
from jobmatcher.api.routes import auth, chat, cv_files, health, ingest, jobs
from jobmatcher.config import configure_tracing, get_settings
from jobmatcher.llm import require_priced_models
from jobmatcher.logs import configure_logging, stop_logging

STATIC = Path(__file__).parent / "static"
CDN_SCRIPTS = (
    "https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js",
    "https://cdn.jsdelivr.net/npm/dompurify@3.4.17/dist/purify.min.js",
)


def _inline_hashes(html: str, tag: str) -> str:
    blocks = re.findall(rf"<{tag}>(.*?)</{tag}>", html, flags=re.DOTALL)
    digests = (base64.b64encode(hashlib.sha256(b.encode()).digest()).decode() for b in blocks)
    return " ".join(f"'sha256-{d}'" for d in digests)


SITE_KEY_META = '<meta name="turnstile-site-key" content="">'


def page_csp(html: str, captcha: bool = False) -> str:
    scripts = [*CDN_SCRIPTS, CAPTCHA_ORIGIN] if captcha else list(CDN_SCRIPTS)
    directives = [
        "default-src 'none'",
        f"script-src {' '.join(scripts)} {_inline_hashes(html, 'script')}",
        f"style-src {_inline_hashes(html, 'style')}",
        "connect-src 'self'",
        "img-src 'self' data:",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
    if captcha:
        directives.append(f"frame-src {CAPTCHA_ORIGIN}")
    return "; ".join(directives)


def index_page(site_key: str) -> str:
    """The page, with the Turnstile site key for the widget; config allows only [A-Za-z0-9_-]."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    if not site_key:
        return html
    return html.replace(SITE_KEY_META, SITE_KEY_META.replace('content=""', f'content="{site_key}"'))


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # LangGraph takes about a second to import, which the first chat would spend blocking
    # every request. Not a top-level import: its langsmith client loads the OpenTelemetry
    # SDK, which importing this module must not (see `telemetry`).
    importlib.import_module("jobmatcher.agent.graph")
    try:
        yield
    finally:
        stop_logging()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    configure_tracing()
    require_priced_models(settings)
    get_authenticator()
    site_key = settings.turnstile_site_key
    page = index_page(site_key)
    index_csp = page_csp(page, captcha=bool(site_key))
    # Swagger UI and ReDoc load floating CDN scripts without a CSP on the origin the session
    # cookie is sent to, and the schema maps the internal API: development only.
    docs = settings.auth_insecure_dev
    app = FastAPI(
        title="Job Matcher",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.add_middleware(UnhandledErrorMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    ingest.check_ingest_token(settings)
    check_forwarded_allow_ips(settings)
    app.add_middleware(
        BodyLimitMiddleware,
        max_bytes=settings.max_request_body_bytes,
        path_limits={
            ingest.router.prefix + "/": settings.ingest_max_body_bytes,
            "/cv/file": settings.cv_file_max_bytes,
        },
    )
    app.add_middleware(DirectOnlyMiddleware, prefixes=(ingest.router.prefix + "/",))
    app.add_middleware(SessionCookieMiddleware)
    app.add_middleware(SecurityHeadersMiddleware, no_csp_paths=NO_CSP_PATHS if docs else ())
    app.add_middleware(RequestIdMiddleware)
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(jobs.router)
    app.include_router(chat.router)
    app.include_router(cv_files.router)
    app.include_router(auth.router)
    app.include_router(ingest.router)
    metrics.instrument(app)

    @app.get("/", include_in_schema=False)
    async def index() -> HTMLResponse:
        return HTMLResponse(page, headers={"Content-Security-Policy": index_csp})

    return app


app = create_app()
