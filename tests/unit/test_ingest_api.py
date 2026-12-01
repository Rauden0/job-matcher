import gzip
import threading

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from pydantic import SecretStr

from jobmatcher.api.main import create_app
from jobmatcher.api.routes import health, ingest
from jobmatcher.config import get_settings
from jobmatcher.db.repository import ListingSync
from jobmatcher.domain import RawPosting
from jobmatcher.ingest.indexer import IndexResult
from jobmatcher.ingest.pipeline import get_indexer

POSTING = {
    "kind": "greenhouse",
    "company": "acme",
    "external_id": "1",
    "url": "https://example.com/1",
    "title": "Python Developer",
    "location": "Brno",
    "description_html": "<p>Python</p>",
}


class RecordingIndexer:
    def __init__(self, fail: bool = False) -> None:
        self.indexed: list[RawPosting] = []
        self.fail = fail

    async def index(self, posting: RawPosting) -> IndexResult:
        if self.fail:
            raise RuntimeError("embedding model not loaded")
        self.indexed.append(posting)
        return IndexResult(job_id=7, changed=True)


def client(indexer: RecordingIndexer) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_indexer] = lambda: indexer
    return TestClient(app)


def test_posting_is_indexed() -> None:
    indexer = RecordingIndexer()
    response = client(indexer).post("/ingest/postings", json=POSTING)
    assert response.status_code == 200
    assert response.json() == {"job_id": 7, "changed": True}
    assert indexer.indexed[0].external_id == "1"


def counted(outcome: str) -> float:
    labels = {"outcome": outcome}
    return REGISTRY.get_sample_value("jobmatcher_ingest_messages_total", labels) or 0.0


def test_ingest_api_counts_each_outcome() -> None:
    before = {outcome: counted(outcome) for outcome in ("ok", "retry")}
    assert client(RecordingIndexer()).post("/ingest/postings", json=POSTING).status_code == 200
    failing = client(RecordingIndexer(fail=True))
    assert failing.post("/ingest/postings", json=POSTING).status_code == 503
    for outcome in ("ok", "retry"):
        assert counted(outcome) == before[outcome] + 1


def test_invalid_posting_is_rejected_for_good() -> None:
    response = client(RecordingIndexer()).post("/ingest/postings", json={"title": "no id"})
    assert response.status_code == 422


@pytest.mark.parametrize("header", ["X-Forwarded-For", "Forwarded", "X-Real-IP"])
def test_a_proxied_ingest_request_is_refused_before_its_body_is_read(header: str) -> None:
    indexer = RecordingIndexer()
    http = client(indexer)
    proxied = {header: "203.0.113.7"}
    assert http.post("/ingest/postings", json=POSTING, headers=proxied).status_code == 404
    malformed = http.post(
        "/ingest/listings",
        content=b"not json",
        headers={**proxied, "Content-Type": "application/json"},
    )
    assert malformed.status_code == 404
    assert http.get("/ingest/ready", headers=proxied).status_code == 404
    assert indexer.indexed == []
    assert http.post("/ingest/postings", json=POSTING).status_code == 200


def test_indexing_failure_asks_for_a_retry() -> None:
    response = client(RecordingIndexer(fail=True)).post("/ingest/postings", json=POSTING)
    assert response.status_code == 503
    assert response.headers["retry-after"] == str(ingest.RETRY_AFTER_S)
    body = response.json()
    assert body["code"] == "ingest_unavailable"
    assert body["detail"] == "indexing failed, retry later"
    assert "embedding model" not in response.text


@pytest.mark.parametrize(
    "body", [{**POSTING, "schema_version": 2}, {"schema_version": 2, "renamed": "shape"}]
)
def test_a_newer_posting_contract_is_held_by_the_repeater(body: dict[str, object]) -> None:
    indexer = RecordingIndexer()
    response = client(indexer).post("/ingest/postings", json=body)
    assert response.status_code == 503
    assert response.headers["retry-after"] == str(ingest.RETRY_AFTER_S)
    assert response.json()["detail"] == "unsupported schema_version, retry later"
    assert indexer.indexed == []


def test_a_newer_listing_contract_is_held_by_the_repeater() -> None:
    http = client(RecordingIndexer())
    response = http.post(
        "/ingest/listings",
        content=gzip.compress(b'{"schema_version": 2, "renamed": "shape"}'),
        headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "unsupported schema_version, retry later"


def test_malformed_listing_is_rejected() -> None:
    response = client(RecordingIndexer()).post("/ingest/listings", content=b"not json")
    assert response.status_code == 422


def test_listing_asks_for_a_retry_when_the_database_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unreachable(*_: object) -> None:
        raise ConnectionRefusedError("connection refused to db.internal:5432")

    monkeypatch.setattr(ingest, "sync_listing", unreachable)
    response = client(RecordingIndexer()).post("/ingest/listings", content=b"{}")
    assert response.status_code == 503
    assert response.headers["retry-after"] == str(ingest.RETRY_AFTER_S)
    assert response.json()["code"] == "ingest_unavailable"
    assert "db.internal" not in response.text


def test_stale_listing_is_answered_with_200(monkeypatch: pytest.MonkeyPatch) -> None:
    async def stale(*_: object) -> ListingSync:
        return ListingSync(0, 0, stale=True)

    monkeypatch.setattr(ingest, "sync_listing", stale)
    response = client(RecordingIndexer()).post("/ingest/listings", content=b"{}")
    assert response.status_code == 200
    assert response.json() == {"reopened": 0, "closed": 0}


class FakeReadiness:
    def __init__(self, database: str = "ok") -> None:
        self.database = database
        self.calls = 0

    async def checks(self) -> dict[str, str]:
        self.calls += 1
        return {"database": self.database}


class FakeWarmup:
    def __init__(self, loaded: bool = True) -> None:
        self._loaded = loaded

    async def loaded(self) -> bool:
        return self._loaded


def ready_client(readiness: FakeReadiness, warmup: FakeWarmup) -> TestClient:
    app = create_app()
    app.dependency_overrides[health.get_readiness] = lambda: readiness
    app.dependency_overrides[ingest.get_embedder_warmup] = lambda: warmup
    return TestClient(app)


def test_ingest_is_ready_when_the_database_answers_and_the_embedder_is_loaded() -> None:
    response = ready_client(FakeReadiness(), FakeWarmup()).get("/ingest/ready")
    assert response.status_code == 200
    assert response.json() == {"database": "ok", "embedder": "ok"}


@pytest.mark.parametrize(
    ("database", "loaded", "detail"),
    [
        ("unavailable", True, "database unavailable"),
        ("ok", False, "embedding model not loaded yet"),
        ("unavailable", False, "database unavailable"),
    ],
)
def test_ingest_is_not_ready_with_retry_after(database: str, loaded: bool, detail: str) -> None:
    response = ready_client(FakeReadiness(database), FakeWarmup(loaded)).get("/ingest/ready")
    assert response.status_code == 503
    assert response.headers["retry-after"] == str(ingest.RETRY_AFTER_S)
    assert response.json()["code"] == "ingest_unavailable"
    assert response.json()["detail"] == detail


def test_ready_probe_checks_the_token_before_anything_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ingest,
        "get_settings",
        lambda: get_settings().model_copy(update={"ingest_token": SecretStr("s3cret")}),
    )
    readiness = FakeReadiness()
    http = ready_client(readiness, FakeWarmup())
    assert http.get("/ingest/ready").status_code == 401
    assert http.get("/ingest/ready", headers={"X-Ingest-Token": "nope"}).status_code == 401
    assert readiness.calls == 0
    ok = http.get("/ingest/ready", headers={"X-Ingest-Token": "s3cret"})
    assert ok.status_code == 200


async def test_embedder_warmup_loads_once_in_a_thread() -> None:
    release = threading.Event()
    threads: list[int] = []

    def load() -> object:
        threads.append(threading.get_ident())
        release.wait(5)
        return object()

    warmup = ingest.EmbedderWarmup(load, wait_s=0.01)
    assert not await warmup.loaded()
    assert not await warmup.loaded()
    release.set()
    warmup.wait_s = 5
    assert await warmup.loaded()
    assert await warmup.loaded()
    assert len(threads) == 1 and threads[0] != threading.get_ident()


async def test_embedder_warmup_tries_a_failed_load_again() -> None:
    attempts: list[int] = []

    def load() -> object:
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("model download failed")
        return object()

    warmup = ingest.EmbedderWarmup(load, wait_s=5)
    assert not await warmup.loaded()
    assert await warmup.loaded()
    assert len(attempts) == 2


def test_openapi_documents_the_ingest_contract() -> None:
    paths = create_app().openapi()["paths"]
    probe = paths["/ingest/ready"]["get"]
    assert {"200", "401", "503"} <= set(probe["responses"])
    for path, method in [
        ("/ingest/ready", "get"),
        ("/ingest/postings", "post"),
        ("/ingest/listings", "post"),
    ]:
        unavailable = paths[path][method]["responses"]["503"]
        assert "Retry-After" in unavailable["headers"], path
    listing = paths["/ingest/listings"]["post"]["requestBody"]["content"]["application/json"]
    assert "scope" in listing["schema"]["properties"]


def test_token_is_required_when_configured(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(
        ingest,
        "get_settings",
        lambda: get_settings().model_copy(update={"ingest_token": SecretStr("s3cret")}),
    )
    http = client(RecordingIndexer())
    refused = http.post("/ingest/postings", json=POSTING)
    assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")
    assert (
        http.post("/ingest/postings", json=POSTING, headers={"X-Ingest-Token": "nope"}).status_code
        == 401
    )
    ok = http.post("/ingest/postings", json=POSTING, headers={"X-Ingest-Token": "s3cret"})
    assert ok.status_code == 200


def test_api_refuses_to_start_without_a_token_outside_dev() -> None:
    settings = get_settings().model_copy(update={"auth_insecure_dev": False})
    with pytest.raises(ValueError, match="INGEST_TOKEN is not set"):
        ingest.check_ingest_token(settings)
    short = settings.model_copy(update={"ingest_token": SecretStr("short")})
    with pytest.raises(ValueError, match="at least 32"):
        ingest.check_ingest_token(short)
    ingest.check_ingest_token(settings.model_copy(update={"ingest_token": SecretStr("x" * 32)}))


def test_ingest_takes_a_posting_over_the_public_body_limit() -> None:
    limit = get_settings().max_request_body_bytes
    big = {**POSTING, "description_html": "<p>" + "Python " * (limit // 7 + 1) + "</p>"}
    indexer = RecordingIndexer()
    assert client(indexer).post("/ingest/postings", json=big).status_code == 200
    huge = {**POSTING, "description_html": "x" * (get_settings().ingest_max_body_bytes + 1)}
    assert client(indexer).post("/ingest/postings", json=huge).status_code == 413


def test_ingest_ignores_session_csrf_rules() -> None:
    response = client(RecordingIndexer()).post(
        "/ingest/postings", json=POSTING, headers={"Sec-Fetch-Site": "cross-site"}
    )
    assert response.status_code == 200
    assert "set-cookie" not in response.headers
