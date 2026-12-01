from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.api import deps
from jobmatcher.api.main import create_app
from jobmatcher.db.models import EMBEDDING_DIM
from jobmatcher.domain import RawPosting
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest.indexer import Indexer
from jobmatcher.search.cache import SearchCache
from jobmatcher.search.embeddings import HashingEmbedder

pytestmark = pytest.mark.integration

EMBEDDER = HashingEmbedder(EMBEDDING_DIM)
PYTHON_CV = "Python developer, Brno. 01/2024 - 01/2026. Python, FastAPI, PostgreSQL, Docker. " * 2
DEVOPS_CV = "DevOps engineer, Brno. 01/2015 - 01/2026. Kubernetes, Terraform, Linux, Docker. " * 2
QUERY = {"q": "python postgresql"}


@pytest.fixture
async def job_id(sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    indexer = Indexer(sessionmaker, HeuristicExtractor(), EMBEDDER)
    result = await indexer.index(
        RawPosting(
            kind="greenhouse",
            company="acme",
            external_id="1",
            url="https://example.com/1",
            title="Python Developer",
            location="Brno",
            description_html=(
                "<p>Hybrid in Brno.</p><h3>Requirements</h3>"
                "<ul><li>3+ years of Python and PostgreSQL</li><li>Kubernetes</li></ul>"
                "<h3>Nice to have</h3><ul><li>Terraform</li></ul>"
            ),
        )
    )
    assert result.job_id is not None
    return result.job_id


@pytest.fixture
def cache() -> SearchCache:
    return SearchCache(16, 60)


@pytest.fixture
def app(
    sessionmaker: async_sessionmaker[AsyncSession],
    cache: SearchCache,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    async def session() -> AsyncIterator[AsyncSession]:
        async with sessionmaker() as s:
            yield s

    app = create_app()
    app.dependency_overrides[deps.get_session] = session
    app.dependency_overrides[deps.get_embedder] = lambda: EMBEDDER
    app.dependency_overrides[deps.get_cv_extractor] = lambda: None
    app.dependency_overrides[deps.get_search_cache] = lambda: cache
    return app


def client(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api")


async def upload(c: httpx.AsyncClient, text: str) -> str:
    response = await c.post("/cv", json={"text": text})
    assert response.status_code == 201
    cv_id: str = response.json()["cv_id"]
    return cv_id


async def test_search_with_own_cv_reports_the_toolbox_fit(app: Any, job_id: int) -> None:
    async with client(app) as owner:
        cv_id = await upload(owner, PYTHON_CV)
        response = await owner.get("/jobs/search", params={**QUERY, "cv_id": cv_id})

    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, max-age=60"
    [hit] = response.json()
    assert hit["job_id"] == job_id
    assert hit["fit"] == {"missing_required": ["kubernetes"], "years_gap": 1.0}


async def test_someone_elses_cv_is_404_even_when_its_fit_is_cached(
    app: Any, cache: SearchCache, job_id: int
) -> None:
    async with client(app) as owner, client(app) as stranger:
        cv_id = await upload(owner, PYTHON_CV)
        assert (await owner.get("/jobs/search", params={**QUERY, "cv_id": cv_id})).is_success
        cached = len(cache)

        foreign = await stranger.get("/jobs/search", params={**QUERY, "cv_id": cv_id})
        unknown = await stranger.get(
            "/jobs/search", params={**QUERY, "cv_id": "00000000-0000-4000-8000-000000000000"}
        )

    assert foreign.status_code == unknown.status_code == 404
    assert foreign.json()["code"] == unknown.json()["code"]
    assert "fit" not in foreign.text
    assert len(cache) == cached


async def test_fit_is_cached_per_cv_and_never_served_to_another(
    app: Any, cache: SearchCache, job_id: int
) -> None:
    async with client(app) as alice, client(app) as bob:
        alice_cv = await upload(alice, PYTHON_CV)
        bob_cv = await upload(bob, DEVOPS_CV)

        plain = await alice.get("/jobs/search", params=QUERY)
        alice_first = await alice.get("/jobs/search", params={**QUERY, "cv_id": alice_cv})
        bob_hit = await bob.get("/jobs/search", params={**QUERY, "cv_id": bob_cv})
        alice_again = await alice.get("/jobs/search", params={**QUERY, "cv_id": alice_cv})
        plain_again = await bob.get("/jobs/search", params=QUERY)

    assert len(cache) == 3
    assert "fit" not in plain.json()[0] and "fit" not in plain_again.json()[0]
    assert plain.headers["cache-control"] == "public, max-age=60"
    assert alice_first.json() == alice_again.json()
    assert alice_first.json()[0]["fit"]["missing_required"] == ["kubernetes"]
    assert bob_hit.json()[0]["fit"]["missing_required"] != ["kubernetes"]


async def test_deleted_cv_is_404_although_its_search_is_cached(app: Any, job_id: int) -> None:
    async with client(app) as owner:
        cv_id = await upload(owner, PYTHON_CV)
        params = {**QUERY, "cv_id": cv_id}
        assert (await owner.get("/jobs/search", params=params)).is_success
        assert (await owner.delete(f"/cv/{cv_id}")).status_code == 204
        assert (await owner.get("/jobs/search", params=params)).status_code == 404
