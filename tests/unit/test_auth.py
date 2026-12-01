import asyncio
import base64
import hashlib
import hmac
import json
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fakes import FakeJwksClient, jwks
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import SecretStr

from jobmatcher.api import deps
from jobmatcher.api.auth import (
    COOKIE_MAX_AGE_S,
    UNTIMED_COOKIE_UNTIL,
    JwksKeys,
    OidcAuth,
    SessionAuth,
    build_authenticator,
    session_key,
)
from jobmatcher.api.main import create_app
from jobmatcher.api.routes import chat as chat_route
from jobmatcher.api.routes import jobs as jobs_route
from jobmatcher.budget.limits import Ticket
from jobmatcher.config import Settings, get_settings
from jobmatcher.cv import job_search
from jobmatcher.cv.service import TurnProfile
from jobmatcher.errors import AuthUnavailable, NotFound
from jobmatcher.search.cache import SearchCache
from jobmatcher.search.embeddings import HashingEmbedder

ISSUER = "https://idp.example"
AUDIENCE = "jobmatcher"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def token(key: rsa.RSAPrivateKey = KEY, kid: str = "k0", **claims: Any) -> str:
    now = int(time.time())
    payload = {"iss": ISSUER, "aud": AUDIENCE, "sub": "user-1", "iat": now, "exp": now + 300}
    payload.update(claims)
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": kid})


def discovery(jwks_uri: str | None = f"{ISSUER}/keys") -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{ISSUER}/.well-known/openid-configuration"
        return httpx.Response(200, json={"issuer": ISSUER, "jwks_uri": jwks_uri})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def jwks_keys(data: dict[str, Any] | None = None) -> JwksKeys:
    return JwksKeys(
        ISSUER, http=discovery, jwks_client=lambda uri: FakeJwksClient(uri, data or jwks(KEY))
    )


def oidc_client(protect_search: bool = False) -> TestClient:
    async def fake_session():  # type: ignore[no-untyped-def]
        yield None

    app = create_app()
    auth = OidcAuth(ISSUER, AUDIENCE, jwks_keys(), protects_search=protect_search)
    app.dependency_overrides[deps.get_authenticator] = lambda: auth
    app.dependency_overrides[deps.get_session] = fake_session
    app.dependency_overrides[deps.get_embedder] = lambda: HashingEmbedder(8)
    return TestClient(app)


def bearer(value: str) -> dict[str, str]:
    return {"authorization": f"Bearer {value}"}


def test_session_cookie_round_trips() -> None:
    auth = SessionAuth(b"k" * 32, secure=True)
    assert auth.verify(auth.sign("abc")) == "abc"


@pytest.mark.parametrize(
    "value", ["", "abc", "abc.", "abc.forged", "abc.def.ghi", "\xe9.x", "abc.\xe9"]
)
def test_unsigned_or_forged_session_cookie_is_rejected(value: str) -> None:
    assert SessionAuth(b"k" * 32, secure=True).verify(value) is None


def test_session_cookie_signed_with_another_key_is_rejected() -> None:
    signed = SessionAuth(b"a" * 32, secure=True).sign("abc")
    assert SessionAuth(b"b" * 32, secure=True).verify(signed) is None


def untimed(key: bytes, session_id: str) -> str:
    """The anonymous cookie value signed before it carried an issue time."""
    digest = hmac.new(key, f"session:{session_id}".encode(), hashlib.sha256).digest()
    return f"{session_id}.{base64.urlsafe_b64encode(digest).rstrip(b'=').decode()}"


@pytest.mark.parametrize(
    ("age_s", "accepted"),
    [(0, True), (COOKIE_MAX_AGE_S - 1, True), (COOKIE_MAX_AGE_S, False), (-60, False)],
)
def test_anonymous_cookie_expires_180_days_after_it_was_issued(age_s: int, accepted: bool) -> None:
    now = [1_800_000_000.0]
    auth = SessionAuth(b"k" * 32, secure=True, clock=lambda: now[0])
    value = auth.sign("abc")
    now[0] += age_s
    assert (auth.verify(value) == "abc") is accepted


def test_the_issue_time_is_signed() -> None:
    auth = SessionAuth(b"k" * 32, secure=True, clock=lambda: 1_800_000_000.0)
    session_id, issued, signature = auth.sign("abc").split(".")
    assert auth.verify(f"{session_id}.{int(issued) - 1}.{signature}") is None
    assert auth.verify(f"{session_id}.{signature}") is None


async def test_an_untimed_cookie_keeps_its_session_and_is_replaced() -> None:
    auth = SessionAuth(b"k" * 32, secure=True, clock=lambda: UNTIMED_COOKIE_UNTIL - 1)
    cookie = f"__Host-jm_session={untimed(b'k' * 32, 'mine')}"
    request = Request({"type": "http", "headers": [(b"cookie", cookie.encode())]})

    assert await auth.authenticate(request) == "session:mine"
    assert request.state.issued_cookie == [auth.cookie_header("mine")]


def test_untimed_cookies_are_refused_after_the_transition() -> None:
    auth = SessionAuth(b"k" * 32, secure=True, clock=lambda: UNTIMED_COOKIE_UNTIL)
    assert auth.verify(untimed(b"k" * 32, "mine")) is None


def test_secure_flag_follows_setting() -> None:
    assert "; Secure" in SessionAuth(b"k" * 32, secure=True).cookie_header("abc")
    assert "Secure" not in SessionAuth(b"k" * 32, secure=False).cookie_header("abc")


def test_secure_cookie_has_the_host_prefix() -> None:
    assert SessionAuth(b"k" * 32, secure=True).cookie_header("abc").startswith("__Host-jm_session=")
    assert SessionAuth(b"k" * 32, secure=False).cookie_header("abc").startswith("jm_session=")


async def test_a_planted_unprefixed_cookie_alone_is_not_adopted() -> None:
    auth = SessionAuth(b"k" * 32, secure=True, clock=lambda: 1_800_000_000.0)
    planted = f"jm_session={auth.sign('attacker')}"
    request = Request({"type": "http", "headers": [(b"cookie", planted.encode())]})

    principal = await auth.authenticate(request)

    assert principal != "session:attacker"
    (issued,) = request.state.issued_cookie
    assert issued.startswith(f"__Host-jm_session={auth.sign(principal.removeprefix('session:'))};")


async def test_host_prefixed_cookie_wins_over_a_planted_legacy_one() -> None:
    auth = SessionAuth(b"k" * 32, secure=True)
    cookies = f"jm_session={auth.sign('planted')}; __Host-jm_session={auth.sign('mine')}"
    request = Request({"type": "http", "headers": [(b"cookie", cookies.encode())]})

    assert await auth.authenticate(request) == "session:mine"
    assert not hasattr(request.state, "issued_cookie")


def test_session_mode_without_secret_refuses_to_start() -> None:
    with pytest.raises(ValueError, match="SESSION_SECRET is not set"):
        session_key(Settings(session_secret=SecretStr(""), auth_insecure_dev=False))


def test_short_session_secret_refuses_to_start_even_in_dev() -> None:
    with pytest.raises(ValueError, match="at least 32"):
        session_key(Settings(session_secret=SecretStr("short"), auth_insecure_dev=True))


def test_insecure_dev_signs_with_a_random_key() -> None:
    settings = Settings(session_secret=SecretStr(""), auth_insecure_dev=True)
    assert session_key(settings) != session_key(settings)


def test_configured_secret_is_the_key() -> None:
    secret = "s" * 40
    assert session_key(Settings(session_secret=SecretStr(secret))) == secret.encode()


def test_oidc_mode_needs_issuer_and_audience() -> None:
    with pytest.raises(ValueError, match="OIDC_ISSUER"):
        Settings(auth_mode="oidc", oidc_issuer=ISSUER)


def test_oidc_mode_builds_oidc_auth_without_session_secret() -> None:
    settings = Settings(
        auth_mode="oidc", oidc_issuer=ISSUER, oidc_audience=AUDIENCE, auth_protect_search=True
    )
    auth = build_authenticator(settings, users=None)  # type: ignore[arg-type]
    assert isinstance(auth, OidcAuth) and auth.protects_search


async def test_jwks_keys_discovers_the_key_set_once() -> None:
    clients: list[FakeJwksClient] = []

    def make(uri: str) -> FakeJwksClient:
        clients.append(FakeJwksClient(uri, jwks(OTHER_KEY, KEY)))
        return clients[-1]

    keys = JwksKeys(ISSUER, http=discovery, jwks_client=make)
    await keys.key_for(token(kid="k1"))
    await keys.key_for(token(kid="k1"))
    assert [c.uris for c in clients] == [[f"{ISSUER}/keys"]]


@pytest.mark.parametrize("jwks_uri", ["http://idp.example/keys", "file:///etc/keys", "https://"])
async def test_jwks_uri_that_is_not_https_is_refused(jwks_uri: str) -> None:
    keys = JwksKeys(ISSUER, http=lambda: discovery(jwks_uri), jwks_client=jwt.PyJWKClient)
    with pytest.raises(AuthUnavailable, match="jwks_uri"):
        await keys.key_for(token())


async def test_jwks_uri_on_another_https_host_is_followed() -> None:
    """Google's discovery document points at www.googleapis.com for its keys."""
    uris: list[str] = []

    def make(uri: str) -> FakeJwksClient:
        uris.append(uri)
        return FakeJwksClient(uri, jwks(KEY))

    keys = JwksKeys(ISSUER, http=lambda: discovery("https://keys.example/certs"), jwks_client=make)
    await keys.key_for(token())
    assert uris == ["https://keys.example/certs"]


async def test_discovery_document_naming_another_issuer_is_refused() -> None:
    def other_issuer() -> httpx.AsyncClient:
        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"issuer": "https://evil.example", "jwks_uri": "x"})

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    keys = JwksKeys(ISSUER, http=other_issuer, jwks_client=jwt.PyJWKClient)
    with pytest.raises(AuthUnavailable, match="another issuer"):
        await keys.key_for(token())


async def test_failed_discovery_is_auth_unavailable() -> None:
    keys = JwksKeys(ISSUER, http=lambda: discovery(None), jwks_client=jwt.PyJWKClient)
    with pytest.raises(AuthUnavailable):
        await keys.key_for(token())


async def test_failed_discovery_is_shared_and_remembered() -> None:
    calls = 0
    now = [0.0]

    def failing() -> httpx.AsyncClient:
        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.01)
            raise httpx.ConnectError("down")

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    keys = JwksKeys(ISSUER, http=failing, jwks_client=jwt.PyJWKClient, clock=lambda: now[0])
    results = await asyncio.gather(
        *(keys.key_for(token()) for _ in range(5)), return_exceptions=True
    )
    assert all(isinstance(r, AuthUnavailable) for r in results)
    with pytest.raises(AuthUnavailable):
        await keys.key_for(token())
    assert calls == 1

    now[0] = 31.0
    with pytest.raises(AuthUnavailable):
        await keys.key_for(token())
    assert calls == 2


def test_valid_token_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    owners: list[str] = []

    async def record(_: Any, cv_id: Any, owner_id: str) -> None:
        owners.append(owner_id)

    monkeypatch.setattr(chat_route, "delete_cv", record)
    response = oidc_client().delete(
        "/cv/00000000-0000-0000-0000-000000000001", headers=bearer(token())
    )
    assert response.status_code == 204
    assert owners == ["oidc:user-1"]
    assert "set-cookie" not in response.headers


@pytest.mark.parametrize(
    "bad",
    [
        token(exp=int(time.time()) - 600),
        token(aud="someone-else"),
        token(iss="https://evil.example"),
        token(key=OTHER_KEY),
        token(kid="unknown"),
        token(sub=""),
        jwt.encode({"iss": ISSUER, "aud": AUDIENCE, "sub": "x"}, KEY, algorithm="RS256"),
        "not-a-jwt",
    ],
    ids=["expired", "audience", "issuer", "signature", "kid", "empty-sub", "no-exp", "garbage"],
)
def test_invalid_token_is_401(bad: str) -> None:
    response = oidc_client().delete("/cv/00000000-0000-0000-0000-000000000001", headers=bearer(bad))
    assert response.status_code == 401
    assert response.json()["code"] == "unauthenticated"
    assert response.headers["www-authenticate"] == "Bearer"


def test_symmetric_token_signed_with_the_public_key_is_401() -> None:
    def b64(data: bytes) -> bytes:
        return base64.urlsafe_b64encode(data).rstrip(b"=")

    header = b64(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "k0"}).encode())
    claims = {"iss": ISSUER, "aud": AUDIENCE, "sub": "x", "exp": int(time.time()) + 60}
    signing_input = header + b"." + b64(json.dumps(claims).encode())
    public_pem = KEY.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    signature = b64(hmac.new(public_pem, signing_input, hashlib.sha256).digest())
    forged = (signing_input + b"." + signature).decode()
    response = oidc_client().delete(
        "/cv/00000000-0000-0000-0000-000000000001", headers=bearer(forged)
    )
    assert response.status_code == 401


def test_chat_without_token_is_401_in_oidc_mode() -> None:
    response = oidc_client().post("/chat", json={"message": "hi"})
    assert response.status_code == 401


def test_non_bearer_scheme_is_401() -> None:
    response = oidc_client().post(
        "/chat", json={"message": "hi"}, headers={"authorization": "Basic dXNlcjpwdw=="}
    )
    assert response.status_code == 401


def test_oidc_mode_limits_by_principal(monkeypatch: pytest.MonkeyPatch) -> None:
    clients: list[str] = []

    class Gate:
        async def count(self, client_id: str) -> Ticket:
            clients.append(client_id)
            return Ticket("chat", client_id, datetime.now(UTC))

        async def admit(self, ticket: Ticket) -> None:
            return None

    async def no_cv(*_: Any) -> TurnProfile:
        return TurnProfile("", "")

    monkeypatch.setattr(chat_route, "get_llm", lambda *_, **__: SimpleNamespace(model="m"))
    monkeypatch.setattr(chat_route, "turn_profile", no_cv)
    monkeypatch.setattr(chat_route, "chat_events", lambda *_: _no_events())
    client = oidc_client()
    client.app.dependency_overrides[deps.get_chat_gate] = Gate  # type: ignore[attr-defined]
    client.app.dependency_overrides[deps.get_answer_cache] = lambda: None  # type: ignore[attr-defined]
    client.post("/chat", json={"message": "hi"}, headers=bearer(token()))
    assert clients == ["oidc:user-1"]


async def _no_events():  # type: ignore[no-untyped-def]
    return
    yield


def _job_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def missing(_: Any, job_id: int) -> None:
        raise NotFound("job", job_id)

    monkeypatch.setattr(jobs_route.repository, "get_job", missing)


def test_job_catalog_is_public_in_oidc_mode_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _job_missing(monkeypatch)
    assert oidc_client().get("/jobs/1").status_code == 404


def test_protected_job_catalog_needs_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    _job_missing(monkeypatch)
    client = oidc_client(protect_search=True)
    assert client.get("/jobs/1").status_code == 401
    assert client.get("/jobs/1", headers=bearer(token())).status_code == 404


def test_health_stays_public_when_search_is_protected() -> None:
    assert oidc_client(protect_search=True).get("/healthz").status_code == 200


class CountingKeys:
    def __init__(self) -> None:
        self.inner = jwks_keys()
        self.calls = 0

    async def key_for(self, token: str) -> Any:
        self.calls += 1
        return await self.inner.key_for(token)


def test_protected_search_verifies_the_token_once(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_hits(*_: Any, **__: Any) -> list[Any]:
        return []

    monkeypatch.setattr(job_search, "search_jobs", no_hits)
    keys = CountingKeys()
    client = oidc_client(protect_search=True)
    auth = OidcAuth(ISSUER, AUDIENCE, keys, protects_search=True)
    client.app.dependency_overrides[deps.get_authenticator] = lambda: auth  # type: ignore[attr-defined]
    client.app.dependency_overrides[deps.get_search_cache] = lambda: SearchCache(4, 0)  # type: ignore[attr-defined]

    response = client.get("/jobs/search", params={"q": "python"}, headers=bearer(token()))
    assert response.status_code == 200
    assert keys.calls == 1


def test_repeated_invalid_tokens_are_refused_before_verification() -> None:
    keys = CountingKeys()
    client = oidc_client()
    auth = OidcAuth(ISSUER, AUDIENCE, keys)
    client.app.dependency_overrides[deps.get_authenticator] = lambda: auth  # type: ignore[attr-defined]
    url = "/cv/00000000-0000-0000-0000-000000000001"

    statuses = [
        client.delete(url, headers=bearer(token(key=OTHER_KEY))).status_code for _ in range(25)
    ]
    assert (
        statuses[: get_settings().auth_failures_per_minute]
        == [401] * get_settings().auth_failures_per_minute
    )
    assert set(statuses[get_settings().auth_failures_per_minute :]) == {429}
    assert keys.calls == get_settings().auth_failures_per_minute


def scope_from(host: str) -> Request:
    return Request({"type": "http", "headers": [], "client": (host, 1234)})


@pytest.mark.parametrize(
    ("host", "key"),
    [
        ("203.0.113.7", "203.0.113.7"),
        ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),
        ("2001:db8:1:2:bbbb::9", "2001:db8:1:2::/64"),
        ("::ffff:203.0.113.7", "203.0.113.7"),
        ("testclient", "testclient"),
    ],
)
def test_client_address_keys_ipv6_by_its_64(host: str, key: str) -> None:
    assert deps.client_address(scope_from(host)) == key


def test_client_address_without_a_client_is_anonymous() -> None:
    assert deps.client_address(Request({"type": "http", "headers": []})) == "anonymous"
