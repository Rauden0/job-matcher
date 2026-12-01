import time
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fakes import FakeJwksClient, jwks
from pydantic import SecretStr, ValidationError

from jobmatcher.api import deps
from jobmatcher.api.auth import JwksKeys, SessionAuth
from jobmatcher.api.login import (
    GOOGLE_ISSUER,
    GitHubLogin,
    GoogleLogin,
    Login,
    LoginProvider,
    safe_next,
)
from jobmatcher.api.main import create_app
from jobmatcher.config import Settings
from jobmatcher.db.users import Identity, first_session_version
from jobmatcher.errors import LoginFailed

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
SECRET = b"k" * 32
BASE = "https://jobs.example"
CLIENT_ID = "client-1.apps.googleusercontent.com"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("/jobs?q=python#top", "/jobs?q=python#top"),
        ("/", "/"),
        (None, "/"),
        ("", "/"),
        ("jobs", "/"),
        ("//evil.example/x", "/"),
        ("/\\evil.example", "/"),
        ("/a\\b", "/"),
        ("https://evil.example", "/"),
        ("/\tx", "/"),
        ("/a b", "/"),
        ("/" + "a" * 600, "/"),
    ],
)
def test_next_is_only_a_path_on_this_site(value: str | None, expected: str) -> None:
    assert safe_next(value) == expected


# Signed-in session cookies


class Users:
    def __init__(self, version: int = 0) -> None:
        self.version = version

    async def valid(self, user_id: int, version: int) -> bool:
        return user_id == 7 and version == self.version


def cookie_value(header: str) -> str:
    return header.split(";")[0].split("=", 1)[1]


async def test_user_cookie_names_the_user_while_its_version_holds() -> None:
    users = Users()
    auth = SessionAuth(SECRET, secure=True, users=users)
    value = cookie_value(auth.user_cookie_header(7, 0))
    assert (await auth.signed_in(value)) is not None
    users.version = 1
    assert (await auth.signed_in(value)) is None


async def test_accounts_start_at_random_versions_that_fit_the_cookie() -> None:
    versions = {first_session_version() for _ in range(16)}
    assert len(versions) == 16 and all(0 <= v < 2**62 for v in versions)
    version = max(versions)
    auth = SessionAuth(SECRET, secure=True, users=Users(version))
    session = await auth.signed_in(cookie_value(auth.user_cookie_header(7, version)))
    assert session is not None and session.version == version


async def test_tampered_or_expired_user_cookie_is_ignored() -> None:
    now = [1_000_000.0]
    auth = SessionAuth(SECRET, secure=True, users=Users(), clock=lambda: now[0])
    value = cookie_value(auth.user_cookie_header(7, 0))
    assert await auth.signed_in(value.replace("u.7.", "u.8.", 1)) is None
    assert await auth.signed_in(value[:-2] + "xx") is None
    assert SessionAuth(b"o" * 32, secure=True, users=Users()).verify_user(value) is None
    now[0] += 31 * 24 * 3600
    assert await auth.signed_in(value) is None


async def test_user_cookie_is_not_an_anonymous_session_and_vice_versa() -> None:
    auth = SessionAuth(SECRET, secure=True, users=Users())
    user_value = cookie_value(auth.user_cookie_header(7, 0))
    anonymous = auth.sign("abc")
    assert auth.verify(user_value) is None
    assert auth.verify_user(anonymous) is None


def test_user_cookie_lives_thirty_days_with_the_session_attributes() -> None:
    header = SessionAuth(SECRET, secure=True).user_cookie_header(7, 0)
    assert header.startswith("__Host-jm_session=u.7.0.")
    assert "Max-Age=2592000; Path=/; HttpOnly; SameSite=Lax; Secure" in header


# The login flow


class FakeProvider:
    id = "github"

    def __init__(self) -> None:
        self.seen: list[tuple[str, str, str, str]] = []

    async def authorization_url(
        self, redirect_uri: str, state: str, challenge: str, nonce: str
    ) -> str:
        return f"https://idp.example/authorize?state={state}&challenge={challenge}"

    async def identity(self, code: str, verifier: str, redirect_uri: str, nonce: str) -> Identity:
        self.seen.append((code, verifier, redirect_uri, nonce))
        return Identity("github", "1", None, "Jan", None)


def login(provider: LoginProvider | None = None, clock: Callable[[], float] = time.time) -> Login:
    providers: dict[str, LoginProvider] = {"github": provider or FakeProvider()}
    return Login(providers, SessionAuth(SECRET, secure=True), SECRET, BASE, clock=clock)


BROWSER = SessionAuth(SECRET, secure=True).sign("victim")


async def test_start_sets_a_pending_login_cookie_for_the_callback_only() -> None:
    result = await login().start("github", "/jobs", BROWSER)
    [cookie] = result.cookies
    assert cookie.startswith("__Secure-jm_oauth=")
    assert "Max-Age=600; Path=/api/auth/callback; HttpOnly; SameSite=Lax; Secure" in cookie
    query = parse_qs(urlsplit(result.location).query)
    assert len(query["state"][0]) >= 40 and len(query["challenge"][0]) == 43


async def pending(flow: Login, browser: str = BROWSER) -> tuple[str, str]:
    result = await flow.start("github", "/jobs", browser)
    state = parse_qs(urlsplit(result.location).query)["state"][0]
    return cookie_value(result.cookies[0]), state


class NoSession:
    """Records used login states, as the `used_login_state` table would."""

    def __init__(self) -> None:
        self.used: set[bytes] = set()

    async def scalar(self, statement: Any) -> bytes | None:
        state = statement.compile().params["state_hash"]
        if state in self.used:
            return None
        self.used.add(state)
        return bytes(state)

    async def commit(self) -> None:
        return None


@pytest.mark.parametrize(
    "tamper",
    [
        lambda cookie, state: (cookie, state + "x"),
        # The second-to-last character carries six real bits (the last one can hold padding
        # bits), and is always replaced by a different one: "A" alone left about one cookie in
        # sixteen unchanged and the test flaky.
        lambda cookie, state: (
            cookie[:-2] + ("B" if cookie[-2] == "A" else "A") + cookie[-1],
            state,
        ),
        lambda cookie, state: (None, state),
        lambda cookie, state: (cookie, ""),
    ],
)
async def test_callback_with_a_wrong_state_or_cookie_fails(
    tamper: Callable[[str, str], tuple[str | None, str]],
) -> None:
    flow = login()
    cookie, state = tamper(*(await pending(flow)))
    params = {"code": "c", "state": state}
    with pytest.raises(LoginFailed) as failed:
        await flow.finish(NoSession(), "github", cookie, params, BROWSER)  # type: ignore[arg-type]
    assert failed.value.code == "invalid_state"


@pytest.mark.parametrize(
    "callback_browser",
    [SessionAuth(SECRET, secure=True).sign("attacker"), "", "garbage"],
)
async def test_a_pending_login_planted_in_another_browser_is_refused(
    callback_browser: str,
) -> None:
    provider = FakeProvider()
    flow = login(provider)
    cookie, state = await pending(flow, BROWSER)
    params = {"code": "attackers-code", "state": state}
    with pytest.raises(LoginFailed) as failed:
        await flow.finish(NoSession(), "github", cookie, params, callback_browser)  # type: ignore[arg-type]
    assert failed.value.code == "invalid_state"
    assert provider.seen == []


async def test_a_browser_without_a_session_gets_one_and_the_login_is_bound_to_it() -> None:
    flow = login()
    result = await flow.start("github", "/jobs", "")
    state_cookie, session_cookie = result.cookies
    assert session_cookie.startswith("__Host-jm_session=")
    issued = cookie_value(session_cookie)
    assert flow.session_auth.verify(issued) is not None
    state = parse_qs(urlsplit(result.location).query)["state"][0]
    with pytest.raises(LoginFailed, match="another browser session"):
        flow._pending(cookie_value(state_cookie), "github", state, "")
    assert flow._pending(cookie_value(state_cookie), "github", state, issued).provider == "github"


async def test_a_signed_in_browser_keeps_its_cookie_and_binds_to_it() -> None:
    flow = login()
    signed_in = cookie_value(flow.session_auth.user_cookie_header(7, 0))
    result = await flow.start("github", "/jobs", signed_in)
    [state_cookie] = result.cookies
    state = parse_qs(urlsplit(result.location).query)["state"][0]
    assert flow._pending(cookie_value(state_cookie), "github", state, signed_in)


async def test_pending_login_expires_after_ten_minutes() -> None:
    now = [1_000_000.0]
    flow = login(clock=lambda: now[0])
    cookie, state = await pending(flow)
    now[0] += 601
    with pytest.raises(LoginFailed, match="no valid pending login"):
        flow._pending(cookie, "github", state, BROWSER)


async def test_pending_login_is_used_once() -> None:
    provider = FakeProvider()
    flow, session = login(provider), NoSession()
    cookie, state = await pending(flow)
    params = {"error": "access_denied", "state": state}
    with pytest.raises(LoginFailed, match="access_denied"):
        await flow.finish(session, "github", cookie, params, BROWSER)  # type: ignore[arg-type]
    params = {"code": "c", "state": state}
    with pytest.raises(LoginFailed, match="already used"):
        await flow.finish(session, "github", cookie, params, BROWSER)  # type: ignore[arg-type]
    assert provider.seen == []


async def test_pending_login_of_another_provider_is_refused() -> None:
    flow = login()
    flow.providers["google"] = FakeProvider()
    cookie, state = await pending(flow)
    with pytest.raises(LoginFailed, match="no valid pending login"):
        flow._pending(cookie, "google", state, BROWSER)


async def test_provider_error_after_a_valid_state_is_reported() -> None:
    flow = login()
    cookie, state = await pending(flow)
    params = {"error": "access_denied", "state": state}
    with pytest.raises(LoginFailed) as failed:
        await flow.finish(NoSession(), "github", cookie, params, BROWSER)  # type: ignore[arg-type]
    assert failed.value.code == "access_denied"


async def test_unknown_provider_fails() -> None:
    with pytest.raises(LoginFailed) as failed:
        await login().start("facebook", None, BROWSER)
    assert failed.value.code == "unknown_provider"


# Google


def id_token(key: rsa.RSAPrivateKey = KEY, **claims: Any) -> str:
    now = int(time.time())
    payload = {
        "iss": GOOGLE_ISSUER,
        "aud": CLIENT_ID,
        "sub": "g-123",
        "iat": now,
        "exp": now + 300,
        "nonce": "n1",
        "email": "jan@example.cz",
        "email_verified": True,
        "name": "Jan Novák",
        "picture": "https://lh3.googleusercontent.com/a/x",
    }
    payload.update(claims)
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": "k0"})


DISCOVERY = {
    "issuer": GOOGLE_ISSUER,
    "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
    "token_endpoint": "https://oauth2.googleapis.com/token",
    "jwks_uri": "https://www.googleapis.com/oauth2/v3/certs",
}


def google(token_response: httpx.Response, discovery: dict[str, Any] = DISCOVERY) -> Any:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/.well-known/openid-configuration":
            return httpx.Response(200, json=discovery)
        assert str(request.url) == DISCOVERY["token_endpoint"]
        return token_response

    def http() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    keys = JwksKeys(
        GOOGLE_ISSUER, http=http, jwks_client=lambda uri: FakeJwksClient(uri, jwks(KEY))
    )
    provider = GoogleLogin(CLIENT_ID, "secret", keys, http=http)
    provider.requests = requests  # type: ignore[attr-defined]
    return provider


async def test_google_authorization_url_asks_for_pkce_and_a_nonce() -> None:
    url = await google(httpx.Response(500)).authorization_url(
        f"{BASE}/api/auth/callback/google", "st", "ch", "n1"
    )
    assert url.startswith(DISCOVERY["authorization_endpoint"] + "?")
    query = parse_qs(urlsplit(url).query)
    assert query["code_challenge_method"] == ["S256"] and query["nonce"] == ["n1"]
    assert query["scope"] == ["openid email profile"] and query["response_type"] == ["code"]


async def test_google_identity_comes_from_the_verified_id_token() -> None:
    provider = google(httpx.Response(200, json={"id_token": id_token()}))
    identity = await provider.identity("code", "verifier", f"{BASE}/cb", "n1")
    assert identity == Identity(
        "google", "g-123", "jan@example.cz", "Jan Novák", "https://lh3.googleusercontent.com/a/x"
    )
    form = parse_qs(provider.requests[-1].content.decode())
    assert form["code_verifier"] == ["verifier"] and form["client_secret"] == ["secret"]


async def test_google_unverified_email_is_not_stored() -> None:
    provider = google(httpx.Response(200, json={"id_token": id_token(email_verified=False)}))
    assert (await provider.identity("c", "v", "r", "n1")).email is None


@pytest.mark.parametrize(
    ("claims", "key", "code"),
    [
        ({"nonce": "other"}, KEY, "invalid_state"),
        ({"aud": "someone-else"}, KEY, "provider_error"),
        ({"iss": "https://evil.example"}, KEY, "provider_error"),
        ({"exp": int(time.time()) - 3600}, KEY, "provider_error"),
        ({}, rsa.generate_private_key(public_exponent=65537, key_size=2048), "provider_error"),
    ],
)
async def test_google_bad_id_token_fails(
    claims: dict[str, Any], key: rsa.RSAPrivateKey, code: str
) -> None:
    provider = google(httpx.Response(200, json={"id_token": id_token(key, **claims)}))
    with pytest.raises(LoginFailed) as failed:
        await provider.identity("c", "v", "r", "n1")
    assert failed.value.code == code


async def test_google_token_errors_and_outages_fail_cleanly() -> None:
    with pytest.raises(LoginFailed) as failed:
        await google(httpx.Response(400, json={"error": "invalid_grant"})).identity(
            "c", "v", "r", "n1"
        )
    assert failed.value.code == "provider_error"
    with pytest.raises(LoginFailed) as failed:
        await google(httpx.Response(503)).identity("c", "v", "r", "n1")
    assert failed.value.code == "provider_unavailable"


async def test_google_discovery_with_a_plain_http_endpoint_is_refused() -> None:
    discovery = {**DISCOVERY, "token_endpoint": "http://oauth2.googleapis.com/token"}
    provider = google(httpx.Response(200, json={"id_token": id_token()}), discovery)
    with pytest.raises(LoginFailed) as failed:
        await provider.identity("c", "v", "r", "n1")
    assert failed.value.code == "provider_unavailable"


# GitHub


def github(routes: dict[str, httpx.Response]) -> tuple[GitHubLogin, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return routes[f"{request.method} {request.url.copy_with(query=None)}"]

    def http() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    return GitHubLogin("gh-id", "gh-secret", http=http), requests


TOKEN = "POST https://github.com/login/oauth/access_token"
USER = "GET https://api.github.com/user"
EMAILS = "GET https://api.github.com/user/emails"


async def test_github_identity_uses_the_primary_verified_email() -> None:
    provider, requests = github(
        {
            TOKEN: httpx.Response(200, json={"access_token": "gho_x", "token_type": "bearer"}),
            USER: httpx.Response(
                200,
                json={"id": 42, "login": "jan", "name": None, "avatar_url": "https://a.gh/u/42"},
            ),
            EMAILS: httpx.Response(
                200,
                json=[
                    {"email": "old@example.cz", "primary": False, "verified": True},
                    {"email": "fake@example.cz", "primary": True, "verified": False},
                    {"email": "jan@example.cz", "primary": True, "verified": True},
                ],
            ),
        }
    )
    identity = await provider.identity("code", "verifier", "https://jobs.example/cb", "")
    assert identity == Identity("github", "42", "jan@example.cz", "jan", "https://a.gh/u/42")
    assert requests[1].headers["authorization"] == "Bearer gho_x"
    assert parse_qs(requests[0].content.decode())["code_verifier"] == ["verifier"]


async def test_github_without_email_access_has_no_email() -> None:
    provider, _ = github(
        {
            TOKEN: httpx.Response(200, json={"access_token": "gho_x"}),
            USER: httpx.Response(200, json={"id": 42, "login": "jan", "avatar_url": "x"}),
            EMAILS: httpx.Response(404),
        }
    )
    identity = await provider.identity("c", "v", "r", "")
    assert identity.email is None and identity.avatar_url is None


@pytest.mark.parametrize("body", [{"error": "bad_verification_code"}, ["not", "an", "object"]])
async def test_github_token_response_without_a_token_fails(body: object) -> None:
    provider, _ = github({TOKEN: httpx.Response(200, json=body)})
    with pytest.raises(LoginFailed) as failed:
        await provider.identity("c", "v", "r", "")
    assert failed.value.code == "provider_error"


async def test_github_unreachable_fails_as_unavailable() -> None:
    def http() -> httpx.AsyncClient:
        def handler(_: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("slow")

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with pytest.raises(LoginFailed) as failed:
        await GitHubLogin("a", "b", http=http).identity("c", "v", "r", "")
    assert failed.value.code == "provider_unavailable"


async def test_github_authorization_url_asks_for_pkce() -> None:
    url = await GitHubLogin("gh-id", "s").authorization_url("https://x/cb", "st", "ch", "")
    query = parse_qs(urlsplit(url).query)
    assert url.startswith("https://github.com/login/oauth/authorize?")
    assert query["code_challenge_method"] == ["S256"] and query["scope"] == ["read:user user:email"]


# Configuration and routes


def test_login_providers_need_id_secret_and_public_url() -> None:
    settings = Settings(
        github_client_id="a", github_client_secret=SecretStr("b"), public_base_url=BASE
    )
    assert settings.login_providers() == ["github"]
    with pytest.raises(ValidationError, match="together"):
        Settings(google_client_id="a")
    with pytest.raises(ValidationError, match="PUBLIC_BASE_URL"):
        Settings(github_client_id="a", github_client_secret=SecretStr("b"))
    with pytest.raises(ValidationError, match="https"):
        Settings(
            github_client_id="a",
            github_client_secret=SecretStr("b"),
            public_base_url="http://jobs.example",
            auth_insecure_dev=False,
        )
    with pytest.raises(ValidationError):
        Settings(public_base_url="https://jobs.example/api")


def client() -> httpx.AsyncClient:
    app = create_app()
    flow = login()
    app.dependency_overrides[deps.get_login] = lambda: flow
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api")


async def test_providers_lists_only_configured_ones() -> None:
    assert deps.get_login() is None
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://api"
    ) as http:
        assert (await http.get("/auth/providers")).json() == []
    async with client() as http:
        assert (await http.get("/auth/providers")).json() == [{"id": "github", "name": "GitHub"}]


async def test_login_redirects_to_the_provider_and_errors_back_to_the_page() -> None:
    async with client() as http:
        response = await http.get("/auth/login/github", params={"next": "//evil.example"})
        assert response.status_code == 302
        assert response.headers["location"].startswith("https://idp.example/authorize?")
        failed = await http.get("/auth/callback/github", params={"code": "c", "state": "s"})
        assert failed.status_code == 302
        assert failed.headers["location"] == "/?login_error=invalid_state"
        assert "jm_oauth=; Max-Age=0" in failed.headers["set-cookie"]
        unknown = await http.get("/auth/login/facebook")
        assert unknown.headers["location"] == "/?login_error=unknown_provider"


async def test_login_is_rate_limited_per_address() -> None:
    async with client() as http:
        statuses = [(await http.get("/auth/login/github")).headers["location"] for _ in range(11)]
    assert statuses[-1] == "/?login_error=rate_limited"
    assert all(s.startswith("https://") for s in statuses[:10])


async def test_logout_needs_a_same_origin_caller_or_json() -> None:
    same_origin = {"Sec-Fetch-Site": "same-origin"}
    async with client() as http:
        assert (await http.post("/auth/logout", headers=same_origin)).status_code == 204
        assert (await http.post("/auth/logout", json={})).status_code == 204
        assert (await http.post("/auth/logout")).status_code == 403
        form = await http.post("/auth/logout", data={"a": "b"}, headers=same_origin)
        assert form.status_code == 403
        for site in ("cross-site", "same-site"):
            forged = await http.post("/auth/logout", json={}, headers={"Sec-Fetch-Site": site})
            assert forged.status_code == 403, site


async def test_logout_leaves_an_anonymous_session_alone() -> None:
    async with client() as http:
        await http.get("/auth/me")
        response = await http.post("/auth/logout", json={})
        assert response.status_code == 204
        assert "set-cookie" not in response.headers


async def test_me_without_a_signed_in_session_is_anonymous() -> None:
    async with client() as http:
        assert (await http.get("/auth/me")).json() == {"authenticated": False}
        assert (await http.delete("/auth/me")).status_code == 401
