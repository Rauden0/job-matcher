import ipaddress
from collections.abc import AsyncIterator, Callable
from datetime import timedelta
from functools import lru_cache
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher import metrics
from jobmatcher.agent.answers import AnswerCache, Flights, PostgresAnswerCache
from jobmatcher.agent.session import ChatGuards
from jobmatcher.api.auth import (
    Authenticator,
    PostgresSessionUsers,
    SessionAuth,
    SessionUsers,
    build_authenticator,
)
from jobmatcher.api.captcha import HEADER, Turnstile
from jobmatcher.api.login import Login, build_login, user_id_of
from jobmatcher.api.methods import UNSAFE_METHODS
from jobmatcher.budget.guard import get_budget_guard
from jobmatcher.budget.ledger import get_usage_ledger
from jobmatcher.budget.limits import (
    DAY,
    WINDOW,
    ChatGate,
    ClientLimiter,
    DuplicateGuard,
    FailureLimiter,
    MemoryRateStore,
    PostgresRateStore,
    Rate,
    RateStore,
    RequestLimiter,
    StreamSlots,
    Ticket,
)
from jobmatcher.config import Settings, get_settings
from jobmatcher.cv.extraction import LLMCvExtractor
from jobmatcher.cv.files import Extractor
from jobmatcher.cv.profile import CvExtractor
from jobmatcher.db.session import get_sessionmaker
from jobmatcher.errors import (
    ClientLimited,
    CsrfRejected,
    JobMatcherError,
    SessionEnded,
    Unauthenticated,
)
from jobmatcher.llm import get_llm
from jobmatcher.search.cache import SearchCache
from jobmatcher.search.embeddings import Embedder, get_embedder


async def get_session() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]
# Closed when the endpoint returns rather than after the response, so a streaming endpoint
# holds no pooled connection while it streams.
EndpointSessionDep = Annotated[AsyncSession, Depends(get_session, scope="function")]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]


@lru_cache
def get_rate_store() -> RateStore:
    if get_settings().rate_limit_backend == "postgres":
        return PostgresRateStore(get_sessionmaker())
    return MemoryRateStore()


@lru_cache
def get_chat_gate() -> ChatGate:
    settings = get_settings()
    limiter = ClientLimiter(
        get_usage_ledger(),
        settings.chat_requests_per_minute,
        settings.chat_daily_tokens_per_client,
        store=get_rate_store(),
    )
    return ChatGate(limiter, get_budget_guard())


ChatGateDep = Annotated[ChatGate, Depends(get_chat_gate)]


@lru_cache
def get_stream_slots() -> StreamSlots:
    s = get_settings()
    hold_s = s.chat_stream_timeout_s + s.chat_slot_grace_s
    return StreamSlots(s.chat_max_streams, s.chat_max_streams_per_client, hold_s)


@lru_cache
def get_duplicate_guard() -> DuplicateGuard:
    return DuplicateGuard(get_settings().chat_duplicate_window_s)


@lru_cache
def get_answer_cache() -> AnswerCache | None:
    ttl_s = get_settings().chat_answer_cache_ttl_s
    if ttl_s == 0:
        return None
    return PostgresAnswerCache(get_sessionmaker(), timedelta(seconds=ttl_s))


@lru_cache
def get_flights() -> Flights:
    return Flights()


def get_chat_guards(
    gate: ChatGateDep,
    slots: Annotated[StreamSlots, Depends(get_stream_slots)],
    duplicates: Annotated[DuplicateGuard, Depends(get_duplicate_guard)],
    answers: Annotated[AnswerCache | None, Depends(get_answer_cache)],
    flights: Annotated[Flights, Depends(get_flights)],
) -> ChatGuards:
    timeout_s = get_settings().chat_stream_timeout_s
    return ChatGuards(gate, slots, duplicates, answers, timeout_s, flights)


ChatGuardsDep = Annotated[ChatGuards, Depends(get_chat_guards)]


@lru_cache
def get_authenticator() -> Authenticator:
    return build_authenticator(get_settings(), get_session_users())


def get_session_users() -> SessionUsers:
    # The sessionmaker is looked up per query, so building the authenticator opens nothing.
    return PostgresSessionUsers(lambda: get_sessionmaker()())


AuthenticatorDep = Annotated[Authenticator, Depends(get_authenticator)]


@lru_cache
def get_auth_failures() -> FailureLimiter:
    return FailureLimiter(get_settings().auth_failures_per_minute, WINDOW.total_seconds())


AuthFailuresDep = Annotated[FailureLimiter, Depends(get_auth_failures)]


def client_host(request: Request) -> str | None:
    return request.client.host if request.client else None


def client_address(request: Request) -> str:
    """The address limits are keyed on: an IPv4 address, or the /64 of an IPv6 one, since a
    single client usually controls a whole /64 and can rotate through it."""
    host = client_host(request)
    if host is None:
        return "anonymous"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.IPv6Network(f"{ip}/64", strict=False))
    return str(ip)


def check_forwarded_allow_ips(settings: Settings) -> None:
    """Run at startup: trusting every peer lets any client name its own address, and with it
    a fresh set of per-client limits."""
    trusted = [entry.strip() for entry in settings.forwarded_allow_ips.split(",")]
    if settings.auth_insecure_dev or not any(_every_peer(entry) for entry in trusted):
        return
    raise ValueError(
        "FORWARDED_ALLOW_IPS trusts every peer; set it to job-matcher-web's fixed address "
        "(WEB_PROXY_IP), or set AUTH_INSECURE_DEV=true for local development"
    )


def _every_peer(entry: str) -> bool:
    if entry == "*":
        return True
    try:
        return ipaddress.ip_network(entry, strict=False).prefixlen == 0
    except ValueError:
        return False


async def authenticate(
    request: Request, auth: Authenticator, failures: FailureLimiter
) -> str | None:
    """Authenticates once per request, however many dependencies ask, and counts invalid
    credentials against the caller's address."""
    if hasattr(request.state, "principal"):
        principal: str | None = request.state.principal
        return principal
    address = client_address(request)
    failures.check(address)
    try:
        principal = await auth.authenticate(request)
    except SessionEnded as exc:
        # Nobody is guessing credentials with a cookie this API signed, so no failure is
        # counted. Routes that work without an identity see none; the rest raise this.
        request.state.session_ended = exc
        principal = None
    except Unauthenticated:
        failures.failed(address)
        raise
    request.state.principal = principal
    return principal


async def get_principal(request: Request, auth: AuthenticatorDep, failures: AuthFailuresDep) -> str:
    principal = await authenticate(request, auth, failures)
    if principal is None:
        ended: SessionEnded | None = getattr(request.state, "session_ended", None)
        if ended is not None:
            raise ended
        raise Unauthenticated("this endpoint needs an Authorization: Bearer token")
    return principal


PrincipalDep = Annotated[str, Depends(get_principal)]


async def get_optional_principal(
    request: Request, auth: AuthenticatorDep, failures: AuthFailuresDep
) -> str | None:
    return await authenticate(request, auth, failures)


OptionalPrincipalDep = Annotated[str | None, Depends(get_optional_principal)]


@lru_cache
def get_login() -> Login | None:
    """Sign-in with Google / GitHub, in session mode and with a provider configured."""
    auth = get_authenticator()
    if not isinstance(auth, SessionAuth):
        return None
    return build_login(get_settings(), auth)


LoginDep = Annotated[Login | None, Depends(get_login)]


def client_key(request: Request, principal: PrincipalDep, auth: AuthenticatorDep) -> str:
    """What per-client limits count against: the principal when it costs an identity at an
    IdP (a bearer token, a Google or GitHub account), so that users behind one NAT do not
    share limits; else the address, since anyone can drop an anonymous session cookie."""
    if auth.limits_by_principal or user_id_of(principal) is not None:
        return principal
    return client_address(request)


ClientKeyDep = Annotated[str, Depends(client_key)]


def get_cv_extractor(client_id: ClientKeyDep) -> CvExtractor | None:
    """The model that reads an uploaded CV for this client; None when only the heuristics do."""
    settings = get_settings()
    if not settings.cv_llm_extraction:
        return None
    llm = get_llm("extraction", client_id=client_id)
    return None if llm is None else LLMCvExtractor(llm, settings.cv_llm_timeout_s)


CvExtractorDep = Annotated[CvExtractor | None, Depends(get_cv_extractor)]


def ceiling_key(request: Request, client_id: ClientKeyDep) -> str | None:
    """The address a signed-in account's requests also count against, at a looser ceiling,
    so that a pile of fresh accounts behind one address does not multiply its limits."""
    return client_address(request) if user_id_of(client_id) is not None else None


CeilingKeyDep = Annotated[str | None, Depends(ceiling_key)]


async def require_search_access(
    request: Request, auth: AuthenticatorDep, failures: AuthFailuresDep
) -> None:
    if auth.protects_search:
        await get_principal(request, auth, failures)


@lru_cache
def get_search_cache() -> SearchCache:
    settings = get_settings()
    # A size of 0 turns the cache off, as a TTL of 0 does.
    enabled = settings.search_cache_size and settings.search_cache_max_mb
    return SearchCache(
        max(settings.search_cache_size, 1),
        settings.search_cache_ttl_s if enabled else 0,
        max_bytes=settings.search_cache_max_mb * 2**20,
    )


SearchCacheDep = Annotated[SearchCache, Depends(get_search_cache)]


def address_ceiling(bucket: str) -> str:
    return f"{bucket}_per_address"


@lru_cache
def get_request_limiter() -> RequestLimiter:
    s = get_settings()
    rates: dict[str, list[Rate]] = {
        "search": [Rate(s.search_requests_per_minute, WINDOW)],
        "cv_upload": [Rate(s.cv_uploads_per_minute, WINDOW), Rate(s.cv_uploads_per_day, DAY)],
        "cv_delete": [Rate(s.cv_deletes_per_minute, WINDOW)],
        "auth": [Rate(s.auth_requests_per_minute, WINDOW)],
    }
    # The chat's own per-client rate is counted by ChatGate; only its ceiling is here.
    per_client = {**rates, "chat": [Rate(s.chat_requests_per_minute, WINDOW)]}
    for bucket in ("cv_upload", "cv_delete", "chat"):
        rates[address_ceiling(bucket)] = [
            Rate(rate.hits * s.signed_in_clients_per_address, rate.window)
            for rate in per_client[bucket]
        ]
    return RequestLimiter(get_rate_store(), rates)


RequestLimiterDep = Annotated[RequestLimiter, Depends(get_request_limiter)]


async def _take(limiter: RequestLimiter, hits: list[tuple[str, str]]) -> list[Ticket]:
    tickets: list[Ticket] = []
    try:
        for bucket, key in hits:
            tickets.append(await limiter.check(bucket, key))
    except ClientLimited:
        for ticket in tickets:
            await limiter.release(ticket)
        raise
    return tickets


def limit(
    bucket: str, refund_on: tuple[type[JobMatcherError], ...] = ()
) -> Callable[..., AsyncIterator[None]]:
    """Counts the request against the bucket's rates, a signed-in account's also against its
    address's ceiling; one that fails with an error in `refund_on` (the server's fault, not
    the client's) is given back."""

    async def check(
        limiter: RequestLimiterDep, client_id: ClientKeyDep, ceiling: CeilingKeyDep
    ) -> AsyncIterator[None]:
        hits = [(bucket, client_id)]
        if ceiling is not None:
            hits.append((address_ceiling(bucket), ceiling))
        tickets = await _take(limiter, hits)
        try:
            yield
        except refund_on:
            for ticket in tickets:
                await limiter.release(ticket)
            raise

    return check


async def limit_chat_address(limiter: RequestLimiterDep, ceiling: CeilingKeyDep) -> None:
    """ChatGate limits each client's turns; a signed-in account's turns also count against its
    address's ceiling."""
    if ceiling is not None:
        await limiter.check(address_ceiling("chat"), ceiling)


async def limit_search(
    request: Request,
    auth: AuthenticatorDep,
    failures: AuthFailuresDep,
    limiter: RequestLimiterDep,
) -> None:
    """Search and job lookups need no identity, so they share one limit by address unless a
    token names the caller; the lookups count too, or the index could be enumerated by id."""
    principal = await authenticate(request, auth, failures) if auth.limits_by_principal else None
    await limiter.check("search", principal or client_address(request))


SAME_ORIGIN_SITES = ("same-origin", "none")


def reject_cross_site(request: Request) -> None:
    """With cookie auth a cross-site page can make the browser send our cookie; SameSite=Lax
    stops that except from sibling subdomains. A form or a no-cors fetch can only send a
    "simple" request: never DELETE and never a JSON content type, which needs a preflight
    this API does not answer."""
    if request.method not in UNSAFE_METHODS:
        return
    _reject_cross_site_fetch(request)
    if request.method != "DELETE" and _media_type(request) != "application/json":
        raise CsrfRejected("state-changing requests need Content-Type: application/json")


def reject_forged_logout(request: Request) -> None:
    """A POST without a body is a "simple" request that any page can send, and SameSite=Lax
    lets a sibling subdomain's carry the cookie. So a browser has to say the request comes
    from this site; a caller that sends no Sec-Fetch-Site has to send JSON."""
    site = request.headers.get("sec-fetch-site")
    if site not in (None, *SAME_ORIGIN_SITES):
        raise CsrfRejected("logout is accepted from this site only")
    if site and not _media_type(request) and request.headers.get("content-length", "0") == "0":
        return
    reject_cross_site(request)


def reject_cross_site_upload(request: Request) -> None:
    """File uploads are multipart, which a form on any site can send. Browsers that send
    Sec-Fetch-Site must say same-origin; older ones are covered by SameSite=Lax, which keeps
    the cookie off cross-site POSTs."""
    if request.method not in UNSAFE_METHODS:
        return
    if _media_type(request) != "multipart/form-data":
        raise CsrfRejected("file uploads need Content-Type: multipart/form-data")
    if request.headers.get("sec-fetch-site", "same-origin") not in SAME_ORIGIN_SITES:
        raise CsrfRejected("file uploads are accepted from this site only")


def _reject_cross_site_fetch(request: Request) -> None:
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise CsrfRejected("cross-site requests are not accepted")


def _media_type(request: Request) -> str:
    return request.headers.get("content-type", "").split(";")[0].strip().lower()


@lru_cache
def get_cv_file_extractor() -> Extractor:
    s = get_settings()
    extractor = Extractor(
        s.cv_extract_timeout_s,
        s.cv_max_concurrent_extractions,
        memory_bytes=s.cv_worker_memory_mb * 1024 * 1024,
        start_timeout_s=s.cv_worker_start_timeout_s,
    )
    metrics.recorder.cv_extract_slots(extractor.busy)
    return extractor


@lru_cache
def get_captcha() -> Turnstile | None:
    settings = get_settings()
    secret = settings.turnstile_secret.get_secret_value()
    if not secret:
        return None
    return Turnstile(secret, hostname=urlsplit(settings.public_base_url).hostname)


async def require_captcha(
    request: Request, captcha: Annotated[Turnstile | None, Depends(get_captcha)]
) -> None:
    if captcha is None:
        return
    await captcha.verify(request.headers.get(HEADER, ""), client_host(request))
