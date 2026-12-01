from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from jobmatcher.agent import loop
from jobmatcher.api import deps
from jobmatcher.api.auth import SessionAuth
from jobmatcher.api.main import create_app
from jobmatcher.config import get_settings

KEY = b"k" * 32


class SignedOut:
    async def valid(self, user_id: int, version: int) -> bool:
        return False


@pytest.fixture
def auth() -> SessionAuth:
    return SessionAuth(KEY, secure=False, users=SignedOut())


@pytest.fixture
def client(auth: SessionAuth) -> Iterator[TestClient]:
    app = create_app()

    async def no_session() -> None:
        return None

    app.dependency_overrides[deps.get_authenticator] = lambda: auth
    app.dependency_overrides[deps.get_session] = no_session
    yield TestClient(app)


def ended_cookie(auth: SessionAuth) -> dict[str, str]:
    return {"cookie": auth.user_cookie_header(7, 0).split(";")[0]}


def test_ended_sign_in_is_401_and_clears_the_cookie(client: TestClient, auth: SessionAuth) -> None:
    response = client.get("/cv", headers=ended_cookie(auth))

    assert (response.status_code, response.json()["code"]) == (401, "session_ended")
    assert response.headers["set-cookie"].startswith("jm_session=; Max-Age=0")


def test_ended_sign_in_is_anonymous_to_me(client: TestClient, auth: SessionAuth) -> None:
    response = client.get("/auth/me", headers=ended_cookie(auth))

    assert response.json() == {"authenticated": False}
    assert response.headers["set-cookie"].startswith("jm_session=; Max-Age=0")


def test_ended_sign_ins_do_not_count_as_failed_credentials(
    client: TestClient, auth: SessionAuth
) -> None:
    codes = {
        client.get("/cv", headers=ended_cookie(auth)).json()["code"]
        for _ in range(get_settings().auth_failures_per_minute + 1)
    }
    assert codes == {"session_ended"}


def get_captcha(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    headers: dict[str, str] | None = None,
    **env: str,
) -> Response:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    try:
        return client.get("/auth/captcha", headers=headers)
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


@pytest.mark.parametrize("site_key", ["", "1x00000000000000000000AA"])
def test_captcha_publishes_the_site_key(
    monkeypatch: pytest.MonkeyPatch, client: TestClient, site_key: str
) -> None:
    response = get_captcha(
        monkeypatch,
        client,
        TURNSTILE_SITE_KEY=site_key,
        TURNSTILE_SECRET="secret" if site_key else "",
    )

    assert response.json() == {"turnstile_site_key": site_key}


def test_captcha_is_cacheable_by_anyone_and_touches_no_session(
    monkeypatch: pytest.MonkeyPatch, client: TestClient, auth: SessionAuth
) -> None:
    default = get_captcha(monkeypatch, client, headers=ended_cookie(auth))
    configured = get_captcha(monkeypatch, client, CAPTCHA_MAX_AGE_S="60")

    assert default.status_code == 200
    assert default.headers["cache-control"] == "public, max-age=300"
    assert configured.headers["cache-control"] == "public, max-age=60"
    # Not even an ended sign-in is answered or cleared: the response is the same for everyone.
    assert "set-cookie" not in default.headers


def test_every_chat_error_has_its_own_code() -> None:
    messages = [value for name, value in vars(loop).items() if name.endswith("_MESSAGE")]

    assert sorted(loop.ERROR_CODES) == sorted(messages)
    assert len(set(loop.ERROR_CODES.values())) == len(messages)
