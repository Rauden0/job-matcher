import base64
import hashlib
import hmac
import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from sqlalchemy.ext.asyncio import AsyncSession

from jobmatcher.api.auth import ALGORITHMS, CLOCK_LEEWAY_S, JwksKeys, SessionAuth
from jobmatcher.config import Settings, get_settings
from jobmatcher.db import users
from jobmatcher.db.models import User
from jobmatcher.db.users import Identity
from jobmatcher.errors import AuthUnavailable, LoginFailed, Unauthenticated
from jobmatcher.logs import get_logger

log = get_logger(__name__)

# The web reaches the API under this prefix (the proxy strips it), so it is part of every URL
# and cookie path the browser sees.
API_PREFIX = "/api"
CALLBACK_PATH = f"{API_PREFIX}/auth/callback"
STATE_COOKIE = "jm_oauth"
MAX_NEXT_CHARS = 512
NAMES = {"google": "Google", "github": "GitHub"}

GOOGLE_ISSUER = "https://accounts.google.com"
# Google's ID tokens carry either form of the issuer.
GOOGLE_ISSUERS = [GOOGLE_ISSUER, "accounts.google.com"]
GITHUB_AUTHORIZE = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN = "https://github.com/login/oauth/access_token"
GITHUB_API = "https://api.github.com"


def default_http() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=get_settings().login_http_timeout_s,
        follow_redirects=False,
        headers={"User-Agent": "jobmatcher"},
    )


HttpFactory = Callable[[], httpx.AsyncClient]


class LoginProvider(Protocol):
    id: str

    async def authorization_url(
        self, redirect_uri: str, state: str, challenge: str, nonce: str
    ) -> str: ...

    async def identity(
        self, code: str, verifier: str, redirect_uri: str, nonce: str
    ) -> Identity: ...


def _clip(value: object, limit: int) -> str | None:
    return value[:limit] if isinstance(value, str) and value.strip() else None


def _https_url(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > 2048 or urlsplit(value).scheme != "https":
        return None
    return value


async def _json(response: httpx.Response) -> Any:
    if response.status_code >= 500:
        raise LoginFailed("provider_unavailable", f"{response.request.url}: {response.status_code}")
    if response.status_code >= 400:
        raise LoginFailed("provider_error", f"{response.request.url}: {response.status_code}")
    try:
        return response.json()
    except ValueError as exc:
        raise LoginFailed("provider_error", f"{response.request.url}: not json") from exc


class GoogleLogin:
    id = "google"

    def __init__(
        self, client_id: str, client_secret: str, keys: JwksKeys, http: HttpFactory = default_http
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.keys = keys
        self.http = http

    async def _endpoint(self, name: str) -> str:
        try:
            url = (await self.keys.metadata()).get(name)
            if not isinstance(url, str):
                raise AuthUnavailable(f"discovery has no {name}")
            self.keys.check_url(url, name)
        except AuthUnavailable as exc:
            raise LoginFailed("provider_unavailable", str(exc)) from exc
        return url

    async def authorization_url(
        self, redirect_uri: str, state: str, challenge: str, nonce: str
    ) -> str:
        query = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "scope": "openid email profile",
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return f"{await self._endpoint('authorization_endpoint')}?{urlencode(query)}"

    async def identity(self, code: str, verifier: str, redirect_uri: str, nonce: str) -> Identity:
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        token_endpoint = await self._endpoint("token_endpoint")
        try:
            async with self.http() as http:
                body = await _json(await http.post(token_endpoint, data=form))
        except httpx.HTTPError as exc:
            raise LoginFailed("provider_unavailable", repr(exc)) from exc
        id_token = body.get("id_token") if isinstance(body, dict) else None
        if not isinstance(id_token, str):
            raise LoginFailed("provider_error", "no id_token in the token response")
        return self._identity(await self._claims(id_token), nonce)

    async def _claims(self, id_token: str) -> dict[str, Any]:
        try:
            key = await self.keys.key_for(id_token)
        except AuthUnavailable as exc:
            raise LoginFailed("provider_unavailable", str(exc)) from exc
        except jwt.PyJWTError as exc:
            raise LoginFailed("provider_error", f"id_token: {exc}") from exc
        try:
            claims: dict[str, Any] = jwt.decode(
                id_token,
                key,
                algorithms=ALGORITHMS,
                audience=self.client_id,
                issuer=GOOGLE_ISSUERS,
                leeway=CLOCK_LEEWAY_S,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise LoginFailed("provider_error", f"id_token: {exc}") from exc
        return claims

    def _identity(self, claims: dict[str, Any], nonce: str) -> Identity:
        if not hmac.compare_digest(str(claims.get("nonce", "")).encode(), nonce.encode()):
            raise LoginFailed("invalid_state", "id_token nonce does not match")
        subject = claims["sub"]
        if not isinstance(subject, str) or not subject:
            raise LoginFailed("provider_error", "id_token has no subject")
        verified = claims.get("email_verified") is True
        return Identity(
            provider=self.id,
            subject=subject,
            email=_clip(claims.get("email"), 320) if verified else None,
            name=_clip(claims.get("name"), 200),
            avatar_url=_https_url(claims.get("picture")),
        )


class GitHubLogin:
    """GitHub is OAuth 2 without OIDC: the user comes from the REST API with the token."""

    id = "github"

    def __init__(
        self, client_id: str, client_secret: str, http: HttpFactory = default_http
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.http = http

    async def authorization_url(
        self, redirect_uri: str, state: str, challenge: str, nonce: str
    ) -> str:
        query = {
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "scope": "read:user user:email",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return f"{GITHUB_AUTHORIZE}?{urlencode(query)}"

    async def identity(self, code: str, verifier: str, redirect_uri: str, nonce: str) -> Identity:
        form = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
        }
        try:
            async with self.http() as http:
                accept = {"Accept": "application/json"}
                token = await _json(await http.post(GITHUB_TOKEN, data=form, headers=accept))
                access_token = _access_token(token)
                headers = {
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                }
                user = await _json(await http.get(f"{GITHUB_API}/user", headers=headers))
                emails = await http.get(f"{GITHUB_API}/user/emails", headers=headers)
        except httpx.HTTPError as exc:
            raise LoginFailed("provider_unavailable", repr(exc)) from exc
        return self._identity(user, emails)

    def _identity(self, user: Any, emails: httpx.Response) -> Identity:
        subject = user.get("id") if isinstance(user, dict) else None
        if not isinstance(subject, int) or isinstance(subject, bool):
            raise LoginFailed("provider_error", "github user has no id")
        return Identity(
            provider=self.id,
            subject=str(subject),
            email=_verified_email(emails),
            name=_clip(user.get("name"), 200) or _clip(user.get("login"), 200),
            avatar_url=_https_url(user.get("avatar_url")),
        )


def _access_token(body: Any) -> str:
    token = body.get("access_token") if isinstance(body, dict) else None
    if isinstance(token, str):
        return token
    # GitHub reports a bad code as 200 with an `error` field.
    error = body.get("error", "?") if isinstance(body, dict) else "?"
    raise LoginFailed("provider_error", f"token: {error}")


def _verified_email(response: httpx.Response) -> str | None:
    """The primary verified address; the public profile email is not verified by GitHub."""
    if response.status_code != 200:
        return None
    try:
        entries = response.json()
    except ValueError:
        return None
    verified = (
        [e for e in entries if isinstance(e, dict) and e.get("verified") is True]
        if isinstance(entries, list)
        else []
    )
    verified.sort(key=lambda e: e.get("primary") is not True)
    return _clip(verified[0].get("email"), 320) if verified else None


def safe_next(value: str | None) -> str:
    """Only a path on this site: `//host` and `/\\host` are other sites to a browser."""
    if not value or len(value) > MAX_NEXT_CHARS or not value.startswith("/"):
        return "/"
    if value.startswith(("//", "/\\")) or "\\" in value:
        return "/"
    if any(ord(c) < 0x21 or ord(c) == 0x7F for c in value):
        return "/"
    parts = urlsplit(value)
    return value if not parts.scheme and not parts.netloc else "/"


def pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode()).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


@dataclass(frozen=True, slots=True)
class PendingLogin:
    provider: str
    state: str
    verifier: str
    nonce: str
    next: str
    expires_at: int
    # A MAC of the session cookie the browser held at the start.
    browser: str


@dataclass(frozen=True, slots=True)
class LoginResult:
    location: str
    cookies: list[str]


class Login:
    """Starts and finishes sign-ins. The pending login (state, PKCE verifier, nonce, `next`)
    lives in a signed cookie scoped to the callback path for ten minutes; the callback clears
    it and stores its state in the database until expiry, so it works once on any replica. The
    pending login is bound to the browser's session cookie, which only this site can set, so a
    pending-login cookie planted from a sibling host fails in any other browser."""

    def __init__(
        self,
        providers: dict[str, LoginProvider],
        session_auth: SessionAuth,
        key: bytes,
        public_base_url: str,
        clock: Callable[[], float] = time.time,
        state_ttl_s: int | None = None,
    ) -> None:
        self.state_ttl_s = get_settings().login_state_ttl_s if state_ttl_s is None else state_ttl_s
        self.providers = providers
        self.session_auth = session_auth
        self.key = key
        self.public_base_url = public_base_url.rstrip("/")
        self.clock = clock
        self.cookie = f"__Secure-{STATE_COOKIE}" if session_auth.secure else STATE_COOKIE

    def names(self) -> list[tuple[str, str]]:
        return [(provider, NAMES[provider]) for provider in self.providers]

    def redirect_uri(self, provider: str) -> str:
        return f"{self.public_base_url}{CALLBACK_PATH}/{provider}"

    def _provider(self, provider: str) -> LoginProvider:
        found = self.providers.get(provider)
        if found is None:
            raise LoginFailed("unknown_provider", f"no provider {provider!r}")
        return found

    async def start(self, provider: str, next_path: str | None, browser: str) -> LoginResult:
        """`browser` is the session cookie the browser sent; one without a session gets a
        fresh anonymous one here, so that there is always a cookie to bind to. A value due for
        renewal is renewed first, so that no later request changes the bound one."""
        issued: list[str] = []
        renewed = self.session_auth.renewal(browser)
        if renewed is None and not self.session_auth.holds_session(browser):
            renewed = self.session_auth.new_session()
        if renewed is not None:
            browser, header = renewed
            issued.append(header)
        verifier, challenge = pkce_pair()
        pending = PendingLogin(
            provider=provider,
            state=secrets.token_urlsafe(32),
            verifier=verifier,
            nonce=secrets.token_urlsafe(32),
            next=safe_next(next_path),
            expires_at=int(self.clock()) + self.state_ttl_s,
            browser=self._mac(f"browser:{browser}"),
        )
        url = await self._provider(provider).authorization_url(
            self.redirect_uri(provider), pending.state, challenge, pending.nonce
        )
        return LoginResult(
            url, [self._state_cookie(self._sign(pending), self.state_ttl_s), *issued]
        )

    def clear_state_cookie(self) -> str:
        return self._state_cookie("", 0)

    async def finish(
        self,
        session: AsyncSession,
        provider: str,
        cookie: str | None,
        params: dict[str, str],
        browser: str,
    ) -> LoginResult:
        """`browser` is the session cookie the callback came with. Only the anonymous session
        it names is claimed, and the binding makes that the session the login started in."""
        login = self._provider(provider)
        pending = self._pending(cookie, provider, params.get("state", ""), browser)
        await self._use_once(session, pending)
        if "error" in params:
            code = "access_denied" if params["error"] == "access_denied" else "provider_error"
            raise LoginFailed(code, f"provider answered {params['error'][:64]!r}")
        code = params.get("code", "")
        if not code:
            raise LoginFailed("provider_error", "callback without a code")
        identity = await login.identity(
            code, pending.verifier, self.redirect_uri(provider), pending.nonce
        )
        user = await users.upsert_user(session, identity)
        principal = users.principal_of(user.id)
        anonymous = self.session_auth.anonymous_principal(browser)
        claimed = await users.move_cvs(session, anonymous, principal) if anonymous else 0
        await session.commit()
        log.info(
            "login provider=%s user=%d claimed_cvs=%d",
            provider,
            user.id,
            claimed,
            extra={"event": "login", "provider": provider, "claimed_cvs": claimed},
        )
        cookies = [
            self.clear_state_cookie(),
            self.session_auth.user_cookie_header(user.id, user.session_version),
        ]
        return LoginResult(f"{self.public_base_url}{pending.next}", cookies)

    def _pending(self, cookie: str | None, provider: str, state: str, browser: str) -> PendingLogin:
        pending = self._unsign(cookie or "")
        if pending is None or pending.provider != provider:
            raise LoginFailed("invalid_state", "no valid pending login for this provider")
        if not state or not hmac.compare_digest(pending.state.encode(), state.encode()):
            raise LoginFailed("invalid_state", "state does not match")
        binding = self._mac(f"browser:{browser}")
        if not hmac.compare_digest(pending.browser.encode(), binding.encode()):
            raise LoginFailed("invalid_state", "the login was started in another browser session")
        return pending

    async def _use_once(self, session: AsyncSession, pending: PendingLogin) -> None:
        expires_at = datetime.fromtimestamp(pending.expires_at, UTC)
        unused = await users.use_login_state(session, pending.state, expires_at)
        # Committed before the code exchange: a sign-in that fails there uses the login up too,
        # and no connection is held while the provider answers.
        await session.commit()
        if not unused:
            raise LoginFailed("invalid_state", "this login was already used")

    def _sign(self, pending: PendingLogin) -> str:
        payload = {
            "p": pending.provider,
            "s": pending.state,
            "v": pending.verifier,
            "n": pending.nonce,
            "next": pending.next,
            "exp": pending.expires_at,
            "b": pending.browser,
        }
        encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
        return f"{encoded}.{self._mac(encoded)}"

    def _unsign(self, value: str) -> PendingLogin | None:
        encoded, _, signature = value.partition(".")
        if not value.isascii() or not encoded:
            return None
        if not hmac.compare_digest(signature.encode(), self._mac(encoded).encode()):
            return None
        try:
            data = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
            pending = PendingLogin(
                str(data["p"]),
                str(data["s"]),
                str(data["v"]),
                str(data["n"]),
                safe_next(str(data["next"])),
                int(data["exp"]),
                str(data["b"]),
            )
        except (ValueError, KeyError, TypeError):
            return None
        return pending if pending.expires_at > self.clock() else None

    def _mac(self, message: str) -> str:
        digest = hmac.new(self.key, f"oauth:{message}".encode(), hashlib.sha256).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()

    def _state_cookie(self, value: str, max_age_s: int) -> str:
        # Not __Host-: that prefix needs Path=/, and the cookie is only for the callback. A
        # sibling host can plant a __Secure- cookie, hence the binding to the session cookie.
        secure = "; Secure" if self.session_auth.secure else ""
        return (
            f"{self.cookie}={value}; Max-Age={max_age_s}; Path={CALLBACK_PATH}; HttpOnly; "
            f"SameSite=Lax{secure}"
        )


def user_id_of(principal: str | None) -> int | None:
    prefix, _, value = (principal or "").partition(":")
    return int(value) if prefix == "user" and value.isdigit() else None


async def current_user(session: AsyncSession, principal: str | None) -> User | None:
    user_id = user_id_of(principal)
    return None if user_id is None else await users.get_user(session, user_id)


async def logout(session: AsyncSession, principal: str | None) -> None:
    """Ends every session of the account: the cookies carry no server-side id to end one."""
    user_id = user_id_of(principal)
    if user_id is not None:
        await users.end_sessions(session, user_id)
        await session.commit()


async def delete_account(session: AsyncSession, principal: str | None) -> None:
    user_id = user_id_of(principal)
    if user_id is None:
        raise Unauthenticated("only a signed-in account can be deleted")
    cvs = await users.delete_user(session, user_id)
    await session.commit()
    log.info("account_deleted cvs=%d", cvs, extra={"event": "account_deleted", "cvs": cvs})


def build_login(settings: Settings, session_auth: SessionAuth) -> Login | None:
    providers: dict[str, LoginProvider] = {}
    for name in settings.login_providers():
        if name == "google":
            keys = JwksKeys(GOOGLE_ISSUER, http=default_http)
            secret = settings.google_client_secret.get_secret_value()
            providers[name] = GoogleLogin(settings.google_client_id, secret, keys)
        else:
            secret = settings.github_client_secret.get_secret_value()
            providers[name] = GitHubLogin(settings.github_client_id, secret)
    if not providers:
        return None
    return Login(providers, session_auth, session_auth.key, settings.public_base_url)
