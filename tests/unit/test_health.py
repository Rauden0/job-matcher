from fastapi.testclient import TestClient

from jobmatcher.api.main import create_app


def test_healthz() -> None:
    client = TestClient(create_app())
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_index_serves_the_chat_page() -> None:
    response = TestClient(create_app()).get("/")
    assert response.status_code == 200
    assert "Job Matcher" in response.text and "/chat" in response.text


def test_large_responses_are_gzipped() -> None:
    response = TestClient(create_app()).get("/", headers={"Accept-Encoding": "gzip"})
    assert response.headers["content-encoding"] == "gzip"


def test_readyz_reports_unavailable_dependencies(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from jobmatcher.api.routes import health

    class DeadEngine:
        def connect(self) -> None:
            raise OSError("connection refused")

    monkeypatch.setattr(health, "get_engine", lambda: DeadEngine())

    app = create_app()
    app.dependency_overrides[health.get_readiness] = lambda: health.Readiness()
    response = TestClient(app).get("/readyz")

    assert response.status_code == 503
    assert response.json() == {"database": "unavailable"}


async def test_readiness_is_cached(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from jobmatcher.api.routes import health

    calls = {"db": 0}

    class Conn:
        async def __aenter__(self) -> "Conn":
            calls["db"] += 1
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def execute(self, _: object) -> None:
            return None

    class Engine:
        def connect(self) -> Conn:
            return Conn()

    monkeypatch.setattr(health, "get_engine", lambda: Engine())
    now = [0.0]
    readiness = health.Readiness(cache_s=5, clock=lambda: now[0])

    for _ in range(3):
        assert await readiness.checks() == {"database": "ok"}
    assert calls == {"db": 1}

    now[0] = 6.0
    await readiness.checks()
    assert calls == {"db": 2}
