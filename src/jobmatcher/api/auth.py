import asyncio
import base64
import hashlib
import hmac
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx
import jwt
from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from jobmatcher.config import Settings
from jobmatcher.db import users
from jobmatcher.errors import AuthUnavailable, SessionEnded, Unauthenticated
from jobmatcher.logs import get_logger

log = get_logger(__name__)

COOKIE = "jm_session"
SECURE_COOKIE = f"__Host-{COOKIE}"
COOKIE_MAX_AGE_S = 180 * 24 * 3600
# Anonymous values without an issue time (`<id>.<signature>`) are accepted, and replaced, until
# every one a browser still holds has passed its Max-Age.
UNTIMED_COOKIE_UNTIL = datetime(2027, 7, 1, tzinfo=UTC).timestamp()
# A signed-in session ends after this long however it is used; the user signs in again.
USER_COOKIE_MAX_AGE_S = 30 * 24 * 3600
USER_PREFIX = "u"
ISSUED_COOKIE = "issued_cookie"
MIN_SECRET_CHARS = 32
# Asymmetric only: a symmetric algorithm would let anyone holding the public JWKS sign tokens.
ALGORITHMS = ["RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "EdDSA"]
CLOCK_LEEWAY_S = 30
DISCOVERY_RETRY_S = 30.0


class Authenticator(Protocol):
    protects_search: bool
    limits_by_principal: bool

    async def authenticate(self, request: Request) -> str | None: ...


@dataclass(frozen=True, slots=True)
class UserSession:
    user_id: int
    version: int
    issued_at: int


class SessionUsers(Protocol):
    async def valid(self, user_id: int, version: int) -> bool: ...


class PostgresSessionUsers:
    """A signed-in cookie holds only while its user exists with the same session version, so
    logout and account deletion end it everywhere."""

    def __init__(self, sessions: Callable[[], AsyncSession]) -> None:
        self.sessions = sessions

    async def valid(self, user_id: int, version: int) -> bool:
        async with self.sessions() as session:
            return await users.session_valid(session, user_id, version)


class SessionAuth:
    """Issues a random id in an HMAC-signed HttpOnly cookie to every caller without one
    (`<id>.<issued>.<signature>`); after login the cookie names the user instead
    (`u.<id>.<version>.<issued>.<signature>`).

    Over HTTPS the cookie is `__Host-` prefixed, which browsers only accept with Secure,
    Path=/ and no Domain, so a sibling subdomain cannot plant or overwrite it. A cookie under
    the unprefixed name is ignored there: anyone on a sibling host or the http:// path can
    plant that one."""

    protects_search = False
    # Anyone can drop the cookie and get a fresh anonymous identity, so anonymous sessions are
    # limited by address; `deps.client_key` keys signed-in accounts by account.
    limits_by_principal = False

    def __init__(
        self,
        key: bytes,
        secure: bool,
        users: SessionUsers | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.key = key
        self.secure = secure
        self.cookie = SECURE_COOKIE if secure else COOKIE
        self.users = users
        self.clock = clock

    async def authenticate(self, request: Request) -> str:
        value = self.cookie_value(request)
        user = await self.signed_in(value)
        if user is not None:
            return users.principal_of(user.user_id)
        if self.signed_user(value) is not None:
            # Answering as an anonymous visitor would look like the CVs are gone, so the
            # caller is told once; without the cookie the next request starts anew.
            request.state.issued_cookie = [self.clear_cookie_header()]
            raise SessionEnded("this sign-in has ended")
        session_id = self.verify(value)
        if session_id is None:
            session_id = secrets.token_urlsafe(24)
            request.state.issued_cookie = [self.cookie_header(session_id)]
        elif (renewed := self.renewal(value)) is not None:
            request.state.issued_cookie = [renewed[1]]
        return f"session:{session_id}"

    def cookie_value(self, request: Request) -> str:
        return request.cookies.get(self.cookie, "")

    def anonymous_principal(self, value: str) -> str | None:
        """The anonymous session a cookie value names, if it names one."""
        session_id = self.verify(value)
        return None if session_id is None else f"session:{session_id}"

    def holds_session(self, value: str) -> bool:
        """Whether a cookie value is one this API signed, anonymous or signed in."""
        return self.verify(value) is not None or self.verify_user(value) is not None

    def new_session(self) -> tuple[str, str]:
        """A fresh anonymous session: its cookie value and the Set-Cookie header."""
        return self._anonymous(secrets.token_urlsafe(24))

    def renewal(self, value: str) -> tuple[str, str] | None:
        """For a valid value without an issue time: one for the same session that has it, and
        its Set-Cookie header."""
        session_id = self.verify(value)
        if session_id is None or value.count(".") != 1:
            return None
        return self._anonymous(session_id)

    def sign(self, session_id: str) -> str:
        payload = f"{session_id}.{int(self.clock())}"
        return f"{payload}.{self._signature(f'anonymous:{payload}')}"

    def verify(self, value: str) -> str | None:
        """The id of the anonymous session a cookie value holds, unless it has expired."""
        payload, _, signature = value.rpartition(".") if value.isascii() else ("", "", "")
        session_id, timed, issued = payload.partition(".")
        domain = "anonymous" if timed else "session"
        expected = self._signature(f"{domain}:{payload}")
        if not session_id or not hmac.compare_digest(signature.encode(), expected.encode()):
            return None
        if not timed:
            return session_id if self.clock() < UNTIMED_COOKIE_UNTIL else None
        if not issued.isdigit() or not 0 <= self.clock() - int(issued) < COOKIE_MAX_AGE_S:
            return None
        return session_id

    async def signed_in(self, value: str) -> UserSession | None:
        session = self.verify_user(value)
        if session is None or self.users is None:
            return None
        if not await self.users.valid(session.user_id, session.version):
            return None
        return session

    def verify_user(self, value: str) -> UserSession | None:
        session = self.signed_user(value)
        if session is None:
            return None
        age = self.clock() - session.issued_at
        return session if 0 <= age < USER_COOKIE_MAX_AGE_S else None

    def signed_user(self, value: str) -> UserSession | None:
        """What a sign-in cookie this API signed names, whether or not it still holds."""
        parts = value.split(".") if value.isascii() else []
        if len(parts) != 5 or parts[0] != USER_PREFIX or not all(p.isdigit() for p in parts[1:4]):
            return None
        payload = ".".join(parts[1:4])
        expected = self._signature(f"user:{payload}")
        if not hmac.compare_digest(parts[4].encode(), expected.encode()):
            return None
        return UserSession(int(parts[1]), int(parts[2]), int(parts[3]))

    def cookie_header(self, session_id: str) -> str:
        return self._anonymous(session_id)[1]

    def _anonymous(self, session_id: str) -> tuple[str, str]:
        value = self.sign(session_id)
        return value, self._header(value, COOKIE_MAX_AGE_S)

    def user_cookie_header(self, user_id: int, version: int) -> str:
        payload = f"{user_id}.{version}.{int(self.clock())}"
        value = f"{USER_PREFIX}.{payload}.{self._signature(f'user:{payload}')}"
        return self._header(value, USER_COOKIE_MAX_AGE_S)

    def clear_cookie_header(self) -> str:
        return self._header("", 0)

    def _header(self, value: str, max_age_s: int) -> str:
        attributes = f"Max-Age={max_age_s}; Path=/; HttpOnly; SameSite=Lax"
        secure = "; Secure" if self.secure else ""
        return f"{self.cookie}={value}; {attributes}{secure}"

    def _signature(self, message: str) -> str:
        digest = hmac.new(self.key, message.encode(), hashlib.sha256).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


class SigningKeys(Protocol):
    async def key_for(self, token: str) -> Any: ...


class JwksKeys:
    """The issuer's signing keys, located through OIDC discovery; PyJWKClient caches the set
    and refetches it when a token names an unknown key id (key rotation). Concurrent callers
    share one discovery attempt, and a failed one is remembered for `retry_after_s`."""

    def __init__(
        self,
        issuer: str,
        http: Callable[[], httpx.AsyncClient] = lambda: httpx.AsyncClient(timeout=5),
        jwks_client: Callable[[str], jwt.PyJWKClient] = lambda uri: jwt.PyJWKClient(
            uri, lifespan=300, timeout=5
        ),
        retry_after_s: float = DISCOVERY_RETRY_S,
        clock: Callable[[], float] = time.monotonic,
        *,
        allow_http: bool = False,
    ) -> None:
        self.issuer = issuer.rstrip("/")
        self.allow_http = allow_http
        self.http = http
        self.jwks_client = jwks_client
        self.retry_after_s = retry_after_s
        self.clock = clock
        self._document: dict[str, Any] | None = None
        self._client: jwt.PyJWKClient | None = None
        self._pending: asyncio.Task[dict[str, Any]] | None = None
        self._failed_until = float("-inf")

    async def key_for(self, token: str) -> Any:
        if self._client is None:
            jwks_uri: str = (await self.metadata())["jwks_uri"]
            self._client = self._client or self.jwks_client(jwks_uri)
        try:
            signing_key = await run_in_threadpool(self._client.get_signing_key_from_jwt, token)
        except jwt.PyJWKClientConnectionError as exc:
            raise AuthUnavailable(f"cannot fetch the issuer's signing keys: {exc}") from exc
        return signing_key.key

    async def metadata(self) -> dict[str, Any]:
        """The issuer's discovery document, fetched once."""
        if self._document is not None:
            return self._document
        if self.clock() < self._failed_until:
            raise AuthUnavailable("OIDC discovery failed recently, not retrying yet")
        if self._pending is None:
            self._pending = asyncio.create_task(self._fetch())
            self._pending.add_done_callback(self._settle)
        document = await asyncio.shield(self._pending)
        self._document = document
        return document

    def _settle(self, task: asyncio.Task[dict[str, Any]]) -> None:
        self._pending = None
        if task.cancelled() or task.exception() is not None:
            self._failed_until = self.clock() + self.retry_after_s

    async def _fetch(self) -> dict[str, Any]:
        url = f"{self.issuer}/.well-known/openid-configuration"
        try:
            async with self.http() as http:
                response = await http.get(url)
                response.raise_for_status()
                document = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AuthUnavailable(f"OIDC discovery at {url} failed: {exc!r}") from exc
        if not isinstance(document, dict):
            raise AuthUnavailable(f"OIDC discovery at {url} returned no document")
        self._check(document, url)
        return document

    def _check(self, document: dict[str, Any], url: str) -> None:
        """The document comes over https from the configured issuer, so its URLs are the
        issuer's word; they still must be https (Google serves its keys from another host,
        www.googleapis.com), and the document must name the issuer it was fetched for."""
        if str(document.get("issuer", "")).rstrip("/") != self.issuer:
            raise AuthUnavailable(f"OIDC discovery at {url} names another issuer")
        jwks_uri = document.get("jwks_uri")
        if not isinstance(jwks_uri, str):
            raise AuthUnavailable(f"OIDC discovery at {url} returned no jwks_uri")
        self.check_url(jwks_uri, "jwks_uri")

    def check_url(self, value: str, name: str) -> None:
        target = urlsplit(value)
        schemes = ("https", "http") if self.allow_http else ("https",)
        if target.scheme not in schemes or not target.netloc:
            raise AuthUnavailable(f"{name} {value} is not https")


class OidcAuth:
    limits_by_principal = True

    def __init__(
        self, issuer: str, audience: str, keys: SigningKeys, protects_search: bool = False
    ) -> None:
        self.issuer = issuer
        self.audience = audience
        self.keys = keys
        self.protects_search = protects_search

    async def authenticate(self, request: Request) -> str | None:
        header = request.headers.get("authorization")
        if header is None:
            return None
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise Unauthenticated("expected an Authorization: Bearer token")
        return f"oidc:{await self._subject(token.strip())}"

    async def _subject(self, token: str) -> str:
        try:
            claims = jwt.decode(
                token,
                await self.keys.key_for(token),
                algorithms=ALGORITHMS,
                audience=self.audience,
                issuer=self.issuer,
                leeway=CLOCK_LEEWAY_S,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise Unauthenticated(f"invalid token: {exc}") from exc
        subject = claims["sub"]
        if not isinstance(subject, str) or not subject:
            raise Unauthenticated("invalid token: empty subject")
        return subject


def session_key(settings: Settings) -> bytes:
    secret = settings.session_secret.get_secret_value()
    if len(secret) >= MIN_SECRET_CHARS:
        return secret.encode()
    if secret:
        raise ValueError(f"SESSION_SECRET must be at least {MIN_SECRET_CHARS} characters")
    if not settings.auth_insecure_dev:
        raise ValueError(
            "SESSION_SECRET is not set; generate one with "
            "`python -c 'import secrets; print(secrets.token_urlsafe(32))'`, "
            "or set AUTH_INSECURE_DEV=true for local development"
        )
    log.warning("SESSION_SECRET is not set: sessions are signed with a key that dies on restart")
    return secrets.token_bytes(32)


def build_authenticator(settings: Settings, users: SessionUsers) -> Authenticator:
    if settings.auth_mode == "oidc":
        keys = JwksKeys(settings.oidc_issuer, allow_http=settings.auth_insecure_dev)
        return OidcAuth(
            settings.oidc_issuer, settings.oidc_audience, keys, settings.auth_protect_search
        )
    return SessionAuth(session_key(settings), secure=settings.session_cookie_secure, users=users)
