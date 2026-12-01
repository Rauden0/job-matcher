import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from fakes import ModelLLM
from fastapi import Request
from fastapi.testclient import TestClient

from jobmatcher.agent import session as chat_session
from jobmatcher.agent.loop import AgentEvent
from jobmatcher.api import deps
from jobmatcher.api.main import create_app
from jobmatcher.api.routes import chat as chat_route
from jobmatcher.budget.limits import Ticket
from jobmatcher.config import get_settings
from jobmatcher.cv.service import StoredCv
from jobmatcher.search.embeddings import HashingEmbedder

CV = {"text": "Python developer " * 5}


class AccountAuth:
    """The signed-in account named by `X-Account`, else one anonymous session."""

    protects_search = False
    limits_by_principal = False

    async def authenticate(self, request: Request) -> str:
        account = request.headers.get("x-account")
        return f"user:{account}" if account else "session:anonymous"


class RecordingGate:
    def __init__(self) -> None:
        self.clients: list[str] = []

    async def count(self, client_id: str) -> Ticket:
        self.clients.append(client_id)
        return Ticket("chat", client_id, datetime.now(UTC))

    async def uncount(self, ticket: Ticket) -> None:
        return None

    async def admit(self, ticket: Ticket) -> None:
        return None


@pytest.fixture(autouse=True)
def limits(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("CV_UPLOADS_PER_MINUTE", "1")
    monkeypatch.setenv("CHAT_REQUESTS_PER_MINUTE", "1")
    monkeypatch.setenv("SIGNED_IN_CLIENTS_PER_ADDRESS", "2")
    get_settings.cache_clear()
    deps.get_request_limiter.cache_clear()
    yield
    get_settings.cache_clear()
    deps.get_request_limiter.cache_clear()


@pytest.fixture
def owners(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    async def fake_create(_: Any, text: str, owner_id: str, __: Any) -> Any:
        seen.append(owner_id)
        return StoredCv(
            uuid.uuid4(),
            chat_route.CvProfile(source="heuristic"),
            datetime(2026, 12, 31, 8, tzinfo=UTC),
        )

    monkeypatch.setattr(deps, "get_llm", lambda *_, **__: None)
    monkeypatch.setattr(chat_route, "create_cv", fake_create)
    return seen


def client(gate: RecordingGate | None = None) -> TestClient:
    async def no_session() -> AsyncIterator[None]:
        yield None

    app = create_app()
    app.dependency_overrides[deps.get_authenticator] = AccountAuth
    app.dependency_overrides[deps.get_session] = no_session
    app.dependency_overrides[deps.get_embedder] = lambda: HashingEmbedder(8)
    app.dependency_overrides[deps.get_chat_gate] = lambda: gate or RecordingGate()
    app.dependency_overrides[deps.get_answer_cache] = lambda: None
    return TestClient(app)


def upload(http: TestClient, account: str | None = None) -> int:
    headers = {"X-Account": account} if account else {}
    return http.post("/cv", json=CV, headers=headers).status_code


def test_anonymous_sessions_behind_one_address_share_its_limit(owners: list[str]) -> None:
    http = client()
    assert [upload(http), upload(http)] == [201, 429]


def test_signed_in_accounts_behind_one_address_have_limits_of_their_own(
    owners: list[str],
) -> None:
    http = client()
    assert [upload(http, "7"), upload(http, "7"), upload(http, "8")] == [201, 429, 201]
    assert owners == ["user:7", "user:8"]


def test_accounts_behind_one_address_share_a_looser_ceiling(owners: list[str]) -> None:
    http = client()
    assert [upload(http, "7"), upload(http, "8"), upload(http, "9")] == [201, 201, 429]
    assert upload(http) == 201


def test_chat_turns_are_counted_per_account_under_the_address_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def answer(*_: Any, **__: Any) -> AsyncIterator[AgentEvent]:
        yield AgentEvent("answer", {"text": "Zkus Heureku.", "unverified_urls": []})

    monkeypatch.setattr(chat_route, "get_llm", lambda *_, **__: ModelLLM())
    monkeypatch.setattr(chat_session, "run_agent", answer)
    gate = RecordingGate()
    http = client(gate)
    statuses = [
        http.post("/chat", json={"message": "hi"}, headers={"X-Account": account}).status_code
        for account in ("7", "8", "9")
    ]
    assert statuses == [200, 200, 429]
    assert gate.clients == ["user:7", "user:8"]
