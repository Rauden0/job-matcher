import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.api import deps
from jobmatcher.api.auth import PostgresSessionUsers, SessionAuth
from jobmatcher.api.login import Login, LoginProvider
from jobmatcher.api.main import create_app
from jobmatcher.db import users
from jobmatcher.db.models import Cv, User
from jobmatcher.db.users import Identity
from jobmatcher.errors import LoginFailed
from jobmatcher.search.embeddings import HashingEmbedder

CV_TEXT = "Python developer v Brně, 5 let praxe s FastAPI, PostgreSQL a Dockerem. " * 2
BASE = "http://jobs.localhost"
KEY = b"k" * 32


class FakeGitHub:
    id = "github"

    def __init__(self) -> None:
        self.subject = "42"

    async def authorization_url(
        self, redirect_uri: str, state: str, challenge: str, nonce: str
    ) -> str:
        assert redirect_uri == f"{BASE}/api/auth/callback/github"
        return f"https://github.example/authorize?state={state}"

    async def identity(self, code: str, verifier: str, redirect_uri: str, nonce: str) -> Identity:
        assert code == "the-code" and verifier
        return Identity("github", self.subject, "jan@example.cz", "Jan", "https://a.gh/42")


@pytest.fixture
def provider() -> FakeGitHub:
    return FakeGitHub()


@pytest.fixture
def app(
    sessionmaker: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    provider: FakeGitHub,
) -> Any:
    async def session() -> AsyncIterator[AsyncSession]:
        async with sessionmaker() as s:
            yield s

    auth = SessionAuth(KEY, secure=False, users=PostgresSessionUsers(sessionmaker))
    providers: dict[str, LoginProvider] = {"github": provider}
    flow = Login(providers, auth, KEY, BASE)
    application = create_app()
    application.dependency_overrides[deps.get_cv_extractor] = lambda: None
    application.dependency_overrides[deps.get_session] = session
    application.dependency_overrides[deps.get_embedder] = lambda: HashingEmbedder(384)
    application.dependency_overrides[deps.get_authenticator] = lambda: auth
    application.dependency_overrides[deps.get_login] = lambda: flow
    return application


def client(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api")


async def sign_in(http: httpx.AsyncClient, next_path: str = "/jobs") -> httpx.Response:
    start = await http.get("/auth/login/github", params={"next": next_path})
    state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
    # The browser sends the pending-login cookie only to /api/auth/callback; the test client
    # talks to the API without the proxy's /api prefix.
    pending = start.cookies["jm_oauth"]
    return await http.get(
        "/auth/callback/github",
        params={"code": "the-code", "state": state},
        headers={"Cookie": f"jm_oauth={pending}; {cookie_header(http)}"},
    )


def cookie_header(http: httpx.AsyncClient) -> str:
    return "; ".join(f"{c.name}={c.value}" for c in http.cookies.jar if c.name == "jm_session")


async def test_login_claims_the_browsers_cvs_and_rotates_the_session(
    app: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client(app) as browser:
        cv_id = (await browser.post("/cv", json={"text": CV_TEXT})).json()["cv_id"]
        anonymous = browser.cookies["jm_session"]

        done = await sign_in(browser)
        assert done.status_code == 302 and done.headers["location"] == f"{BASE}/jobs"
        signed_in = done.cookies["jm_session"]
        assert signed_in != anonymous and signed_in.startswith("u.")

        me = (await browser.get("/auth/me")).json()
        assert me == {
            "authenticated": True,
            "provider": "github",
            "name": "Jan",
            "email": "jan@example.cz",
            "avatar_url": "https://a.gh/42",
        }
        assert [c["cv_id"] for c in (await browser.get("/cv")).json()] == [cv_id]

    async with client(app) as other_device:
        await sign_in(other_device)
        assert [c["cv_id"] for c in (await other_device.get("/cv")).json()] == [cv_id]

    async with sessionmaker() as session:
        cv = await session.get(Cv, uuid.UUID(cv_id))
        user = (await session.execute(select(User))).scalar_one()
    assert cv is not None and cv.owner_id == f"user:{user.id}"


async def test_a_pending_login_planted_from_another_browser_claims_nothing(
    app: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client(app) as attacker:
        start = await attacker.get("/auth/login/github")
        state = parse_qs(urlsplit(start.headers["location"]).query)["state"][0]
        planted = start.cookies["jm_oauth"]
    async with client(app) as victim:
        cv_id = (await victim.post("/cv", json={"text": CV_TEXT})).json()["cv_id"]
        callback = await victim.get(
            "/auth/callback/github",
            params={"code": "the-code", "state": state},
            headers={"Cookie": f"jm_oauth={planted}; {cookie_header(victim)}"},
        )
        assert callback.headers["location"] == "/?login_error=invalid_state"
        assert (await victim.get("/auth/me")).json() == {"authenticated": False}
        assert [c["cv_id"] for c in (await victim.get("/cv")).json()] == [cv_id]
    async with sessionmaker() as session:
        assert await session.scalar(select(func.count()).select_from(User)) == 0


async def test_a_login_finished_on_one_replica_is_refused_by_another(
    sessionmaker: async_sessionmaker[AsyncSession], provider: FakeGitHub
) -> None:
    auth = SessionAuth(KEY, secure=False)
    first, second = (Login({"github": provider}, auth, KEY, BASE) for _ in range(2))
    browser = auth.sign("victim")
    started = await first.start("github", "/", browser)
    state = parse_qs(urlsplit(started.location).query)["state"][0]
    cookie = started.cookies[0].split(";")[0].split("=", 1)[1]
    params = {"code": "the-code", "state": state}
    async with sessionmaker() as session:
        await first.finish(session, "github", cookie, params, browser)
    async with sessionmaker() as session:
        with pytest.raises(LoginFailed, match="already used"):
            await second.finish(session, "github", cookie, params, browser)


async def test_an_old_anonymous_cookie_does_not_reach_claimed_cvs(app: Any) -> None:
    async with client(app) as browser:
        cv_id = (await browser.post("/cv", json={"text": CV_TEXT})).json()["cv_id"]
        anonymous = browser.cookies["jm_session"]
        await sign_in(browser)
    async with client(app) as attacker:
        attacker.cookies.set("jm_session", anonymous)
        assert (await attacker.get("/cv")).json() == []
        assert (await attacker.delete(f"/cv/{cv_id}")).status_code == 404


async def test_logout_ends_every_session_of_the_account(app: Any) -> None:
    async with client(app) as browser:
        cookie = (await sign_in(browser)).cookies["jm_session"]
        assert (await browser.get("/auth/me")).json()["authenticated"] is True

        out = await browser.post("/auth/logout", headers={"Sec-Fetch-Site": "same-origin"})
        assert out.status_code == 204
        assert "jm_session=; Max-Age=0" in out.headers["set-cookie"]

    async with client(app) as stolen:
        stolen.cookies.set("jm_session", cookie)
        assert (await stolen.get("/auth/me")).json() == {"authenticated": False}


async def test_an_id_issued_again_does_not_accept_the_earlier_accounts_cookie(
    app: Any, sessionmaker: async_sessionmaker[AsyncSession], provider: FakeGitHub
) -> None:
    async with client(app) as earlier:
        cookie = (await sign_in(earlier)).cookies["jm_session"]
    async with sessionmaker() as session:
        # What a restore of an older dump or a 0011 down/up does to the id sequence.
        await session.execute(text("TRUNCATE users RESTART IDENTITY"))
        await session.commit()
    provider.subject = "43"
    async with client(app) as later:
        await sign_in(later)
        assert (await later.get("/auth/me")).json()["authenticated"] is True
    async with sessionmaker() as session:
        assert (await session.execute(select(User.id))).scalars().all() == [1]

    async with client(app) as stale:
        stale.cookies.set("jm_session", cookie)
        assert cookie.startswith("u.1.")
        assert (await stale.get("/auth/me")).json() == {"authenticated": False}


async def test_signing_in_again_updates_the_profile_and_keeps_one_user(
    app: Any, sessionmaker: async_sessionmaker[AsyncSession], provider: FakeGitHub
) -> None:
    async with client(app) as browser:
        await sign_in(browser)
        await sign_in(browser)
        provider.subject = "43"
        await sign_in(browser)
    async with sessionmaker() as session:
        assert await session.scalar(select(func.count()).select_from(User)) == 2


async def test_delete_me_removes_the_account_and_its_cvs(
    app: Any, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client(app) as browser:
        await browser.post("/cv", json={"text": CV_TEXT})
        await sign_in(browser)
        await browser.post("/cv", json={"text": CV_TEXT})
        assert len((await browser.get("/cv")).json()) == 2

        gone = await browser.delete("/auth/me")
        assert gone.status_code == 204
        assert (await browser.get("/auth/me")).json() == {"authenticated": False}

    async with client(app) as stranger:
        await stranger.post("/cv", json={"text": CV_TEXT})

    async with sessionmaker() as session:
        assert await session.scalar(select(func.count()).select_from(User)) == 0
        owners = (await session.execute(select(Cv.owner_id))).scalars().all()
    assert len(owners) == 1 and owners[0] is not None and owners[0].startswith("session:")


async def test_account_deletion_waits_for_a_cv_being_stored_and_deletes_it(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async with sessionmaker() as session:
        user = await users.upsert_user(session, Identity("github", "7", None, None, None))
        await session.commit()
    owner = users.principal_of(user.id)

    async with sessionmaker() as upload, sessionmaker() as removal:
        assert await users.hold_owner(upload, owner)
        upload.add(Cv(owner_id=owner, raw_text=CV_TEXT, profile={}))
        await upload.flush()
        deletion = asyncio.create_task(users.delete_user(removal, user.id))
        done, _ = await asyncio.wait({deletion}, timeout=0.5)
        assert not done
        await upload.commit()
        assert await asyncio.wait_for(deletion, timeout=10) == 1
        await removal.commit()

    async with sessionmaker() as session:
        assert await session.scalar(select(func.count()).select_from(Cv)) == 0
        assert not await users.hold_owner(session, owner)
