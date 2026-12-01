import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from jobmatcher.api import deps
from jobmatcher.api.main import create_app
from jobmatcher.api.routes import jobs as jobs_route
from jobmatcher.cv import job_search
from jobmatcher.errors import NotFound
from jobmatcher.search.cache import SearchCache, filters_key
from jobmatcher.search.embeddings import HashingEmbedder
from jobmatcher.search.hybrid import (
    SNIPPET_CHARS,
    HitFit,
    SearchFilters,
    SearchHit,
    short_snippet,
)


class Index:
    def __init__(self) -> None:
        self.version = 1

    async def __call__(self, session: object) -> int:
        return self.version


def make_app(index: Index | None = None, ttl_s: int = 60) -> FastAPI:
    async def fake_session():  # type: ignore[no-untyped-def]
        yield None

    app = create_app()
    cache = SearchCache(16, ttl_s, version=index or Index())
    app.dependency_overrides[deps.get_session] = fake_session
    app.dependency_overrides[deps.get_embedder] = lambda: HashingEmbedder(8)
    app.dependency_overrides[deps.get_search_cache] = lambda: cache
    return app


def test_search_passes_filters(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured: dict[str, object] = {}

    async def fake_search(session, embedder, q, filters: SearchFilters, k, mode):  # type: ignore[no-untyped-def]
        captured.update(q=q, filters=filters, k=k, mode=mode)
        return [
            SearchHit(
                job_id=1,
                title="Python Dev",
                company="acme",
                location="Brno",
                url="u",
                seniority="medior",
                years_required_min=2,
                remote_policy="hybrid",
                snippet="...",
                score=0.03,
            )
        ]

    monkeypatch.setattr(job_search, "search_jobs", fake_search)
    response = TestClient(make_app()).get(
        "/jobs/search",
        params={
            "q": "python",
            "remote_policy": ["hybrid", "remote_region"],
            "max_years_required": 3,
        },
    )

    assert response.status_code == 200
    assert response.json()[0]["title"] == "Python Dev"
    filters = captured["filters"]
    assert isinstance(filters, SearchFilters)
    assert filters.remote_policy == ["hybrid", "remote_region"]
    assert filters.max_years_required == 3


def test_search_validates_query() -> None:
    app = create_app()
    assert TestClient(app).get("/jobs/search", params={"q": "x"}).status_code == 422


def test_job_id_outside_bigint_is_422() -> None:
    app = create_app()
    assert TestClient(app).get("/jobs/99999999999999999999").status_code == 422
    assert TestClient(app).get("/jobs/0").status_code == 422


def test_search_passes_deal_breakers_as_exclude(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured: list[SearchFilters] = []

    async def fake_search(session, embedder, q, filters: SearchFilters, k, mode):  # type: ignore[no-untyped-def]
        captured.append(filters)
        return []

    monkeypatch.setattr(job_search, "search_jobs", fake_search)
    params = {"q": "python", "exclude": ["Agentura", " noční směny "]}
    assert TestClient(make_app()).get("/jobs/search", params=params).status_code == 200
    assert captured[0].exclude == ["Agentura", "noční směny"]


@pytest.mark.parametrize(
    "exclude", [[f"t{i}" for i in range(21)], ["x" * 51], [""], ["  "], ["nights", ""]]
)
def test_search_bounds_exclude(exclude: list[str]) -> None:
    response = TestClient(create_app()).get(
        "/jobs/search", params={"q": "python", "exclude": exclude}
    )
    assert response.status_code == 422


def test_search_bounds_city_and_tech() -> None:
    client = TestClient(create_app())
    too_long_city = {"q": "python", "city": "x" * 101}
    too_many_tech = {"q": "python", "tech": [f"t{i}" for i in range(11)]}
    too_long_tech = {"q": "python", "tech": ["x" * 51]}
    for params in (too_long_city, too_many_tech, too_long_tech):
        assert client.get("/jobs/search", params=params).status_code == 422


def test_job_lookups_share_the_search_limit(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    async def fake_get_job(session: object, job_id: int) -> object:
        raise NotFound("job", job_id)

    monkeypatch.setenv("SEARCH_REQUESTS_PER_MINUTE", "3")
    deps.get_settings.cache_clear()
    monkeypatch.setattr(jobs_route.repository, "get_job", fake_get_job)
    try:
        client = TestClient(make_app())
        statuses = [client.get(f"/jobs/{i}").status_code for i in range(1, 5)]
    finally:
        monkeypatch.delenv("SEARCH_REQUESTS_PER_MINUTE")
        deps.get_settings.cache_clear()
    assert statuses == [404, 404, 404, 429]


def test_search_is_rate_limited_per_address(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    async def fake_search(*_: object, **__: object) -> list[SearchHit]:
        return []

    monkeypatch.setenv("SEARCH_REQUESTS_PER_MINUTE", "3")
    deps.get_settings.cache_clear()
    monkeypatch.setattr(job_search, "search_jobs", fake_search)
    try:
        client = TestClient(make_app())
        statuses = [client.get("/jobs/search", params={"q": f"q{i}"}).status_code for i in range(4)]
    finally:
        monkeypatch.delenv("SEARCH_REQUESTS_PER_MINUTE")
        deps.get_settings.cache_clear()
    assert statuses == [200, 200, 200, 429]


def _counting_search(monkeypatch) -> list[str]:  # type: ignore[no-untyped-def]
    queries: list[str] = []

    async def fake_search(session, embedder, q, filters, k, mode):  # type: ignore[no-untyped-def]
        queries.append(q)
        return []

    monkeypatch.setattr(job_search, "search_jobs", fake_search)
    return queries


def test_repeated_search_is_served_from_cache_until_the_index_changes(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    queries = _counting_search(monkeypatch)
    index = Index()
    client = TestClient(make_app(index))
    first = client.get("/jobs/search", params={"q": "python  brno"})
    client.get("/jobs/search", params={"q": " python brno"})
    client.get("/jobs/search", params={"q": "python brno", "k": 5})
    index.version = 2
    client.get("/jobs/search", params={"q": "python brno"})
    assert queries == ["python brno"] * 3
    assert first.headers["cache-control"] == "public, max-age=60"


def test_search_cache_off_sends_no_cache_header(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    queries = _counting_search(monkeypatch)
    client = TestClient(make_app(ttl_s=0))
    response = client.get("/jobs/search", params={"q": "python"})
    client.get("/jobs/search", params={"q": "python"})
    assert len(queries) == 2
    assert "cache-control" not in response.headers


def test_protected_search_is_cached_privately(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    class Protected:
        protects_search = True
        limits_by_principal = True

        async def authenticate(self, request: object) -> str:
            return "oidc:alice"

    _counting_search(monkeypatch)
    app = make_app()
    app.dependency_overrides[deps.get_authenticator] = Protected
    response = TestClient(app).get("/jobs/search", params={"q": "python"})
    assert response.headers["cache-control"] == "private, max-age=60"


def _hit(snippet: str, job_id: int = 1) -> SearchHit:
    return SearchHit(
        job_id=job_id,
        title="Python Dev",
        company="acme",
        location="Brno",
        url=f"https://jobs.example/{job_id}",
        seniority=None,
        years_required_min=None,
        remote_policy=None,
        snippet=snippet,
        score=0.03,
    )


def test_search_returns_a_short_snippet_cut_at_a_word(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    async def fake_search(*_: object, **__: object) -> list[SearchHit]:
        return [_hit("slovo " * 1000)]

    monkeypatch.setattr(job_search, "search_jobs", fake_search)
    [hit] = TestClient(make_app()).get("/jobs/search", params={"q": "python"}).json()
    assert len(hit["snippet"]) <= SNIPPET_CHARS
    assert hit["snippet"].endswith("slovo…")


def test_short_snippet_keeps_short_text_and_cuts_one_long_word() -> None:
    assert short_snippet("Krátký text.") == "Krátký text."
    assert short_snippet("x" * 500) == "x" * (SNIPPET_CHARS - 1) + "…"


def test_filters_in_another_order_or_case_share_the_cache(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    queries = _counting_search(monkeypatch)
    client = TestClient(make_app())
    client.get(
        "/jobs/search",
        params={
            "q": "python",
            "city": "Brno",
            "tech": ["Python", "sql"],
            "seniority": ["junior", "medior"],
        },
    )
    client.get(
        "/jobs/search",
        params={
            "q": "python",
            "city": "brno",
            "tech": ["SQL", "python"],
            "seniority": ["medior", "junior"],
        },
    )
    client.get("/jobs/search", params={"q": "python", "city": "Praha"})
    assert len(queries) == 2


async def test_search_cache_hit_reports_only_the_time_it_is_still_served_for() -> None:
    now = [100.0]
    cache = SearchCache(10, 60, version=Index(), clock=lambda: now[0])

    async def run() -> list[SearchHit]:
        return [_hit("python")]

    _, fresh = await cache.fetch(None, ("a",), run)  # type: ignore[arg-type]
    now[0] += 45
    hits, left = await cache.fetch(None, ("a",), run)  # type: ignore[arg-type]

    assert (fresh, left, len(hits)) == (60, 15, 1)


async def test_search_cache_is_bounded_by_bytes() -> None:
    cache = SearchCache(100, 60, version=Index(), max_bytes=20_000)

    async def run() -> list[SearchHit]:
        return [_hit("x" * SNIPPET_CHARS, i) for i in range(10)]

    for q in ("a", "b", "c", "d"):
        await cache.fetch(None, (q,), run)  # type: ignore[arg-type]
    assert 0 < len(cache) < 4
    assert cache.bytes <= 20_000


class HeaderAuth:
    """The caller named by an X-User header."""

    protects_search = False
    limits_by_principal = False

    async def authenticate(self, request: Request) -> str:
        return request.headers.get("x-user", "anonymous")


CV_ID = str(uuid.uuid4())
ALICE = {"x-user": "alice"}
BOB = {"x-user": "bob"}


def _fit_app(monkeypatch, fitted: list[str]) -> TestClient:  # type: ignore[no-untyped-def]
    async def fake_search(*_: object, **__: object) -> list[SearchHit]:
        return [_hit("python")]

    async def fake_owned_cv(session: object, cv_id: uuid.UUID, owner: str) -> object:
        if str(cv_id) != CV_ID or owner != "alice":
            raise NotFound("cv", cv_id)
        return SimpleNamespace(id=cv_id, owner_id=owner)

    async def fake_with_fit(session: object, cv: object, hits: list[SearchHit]) -> list[SearchHit]:
        fitted.append(str(getattr(cv, "owner_id", "")))
        fit = HitFit(missing_required=["kubernetes"], years_gap=1.0)
        return [h.model_copy(update={"fit": fit}) for h in hits]

    monkeypatch.setattr(job_search, "search_jobs", fake_search)
    monkeypatch.setattr(job_search, "owned_cv", fake_owned_cv)
    monkeypatch.setattr(job_search, "with_fit", fake_with_fit)
    app = make_app()
    app.dependency_overrides[deps.get_authenticator] = HeaderAuth
    return TestClient(app)


def test_search_without_cv_has_no_fit_key(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    client = _fit_app(monkeypatch, [])
    response = client.get("/jobs/search", params={"q": "python"})
    [hit] = response.json()
    assert "fit" not in hit
    assert response.headers["cache-control"] == "public, max-age=60"


def test_search_with_own_cv_has_fit_and_is_cached_privately(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    client = _fit_app(monkeypatch, [])
    response = client.get("/jobs/search", params={"q": "python", "cv_id": CV_ID}, headers=ALICE)
    assert response.status_code == 200
    assert response.json()[0]["fit"] == {"missing_required": ["kubernetes"], "years_gap": 1.0}
    assert response.headers["cache-control"] == "private, max-age=60"


def test_search_with_someone_elses_or_unknown_cv_is_404(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    client = _fit_app(monkeypatch, [])
    foreign = client.get("/jobs/search", params={"q": "python", "cv_id": CV_ID}, headers=BOB)
    unknown = client.get(
        "/jobs/search", params={"q": "python", "cv_id": str(uuid.uuid4())}, headers=ALICE
    )
    assert foreign.status_code == unknown.status_code == 404
    assert foreign.json()["code"] == unknown.json()["code"]


def test_search_with_a_malformed_cv_id_is_422() -> None:
    response = TestClient(create_app()).get("/jobs/search", params={"q": "py", "cv_id": "1"})
    assert response.status_code == 422


def test_fit_responses_are_cached_per_cv_and_apart_from_plain_ones(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    fitted: list[str] = []
    client = _fit_app(monkeypatch, fitted)
    with_cv = {"q": "python", "cv_id": CV_ID}
    client.get("/jobs/search", params={"q": "python"})
    client.get("/jobs/search", params=with_cv, headers=ALICE)
    client.get("/jobs/search", params=with_cv, headers=ALICE)
    plain = client.get("/jobs/search", params={"q": "python"})
    assert fitted == ["alice"]
    assert "fit" not in plain.json()[0]
    assert client.get("/jobs/search", params=with_cv, headers=BOB).status_code == 404


def test_search_with_cv_and_cache_off_is_still_private(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    client = _fit_app(monkeypatch, [])
    client.app.dependency_overrides[deps.get_search_cache] = lambda: SearchCache(16, 0)  # type: ignore[attr-defined]
    response = client.get("/jobs/search", params={"q": "python", "cv_id": CV_ID}, headers=ALICE)
    assert response.headers["cache-control"] == "private"


async def test_cache_weighs_the_fit() -> None:
    cache = SearchCache(100, 60, version=Index())
    fit = HitFit(missing_required=["x" * 1000], years_gap=None)

    async def plain() -> list[SearchHit]:
        return [_hit("x")]

    async def fitted() -> list[SearchHit]:
        return [_hit("x").model_copy(update={"fit": fit})]

    await cache.fetch(None, ("a",), plain)  # type: ignore[arg-type]
    before = cache.bytes
    await cache.fetch(None, ("b",), fitted)  # type: ignore[arg-type]
    assert cache.bytes - 2 * before > 1000


def test_search_query_of_whitespace_is_rejected(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    async def fake_search(*_: object, **__: object) -> list[SearchHit]:
        raise AssertionError("an empty query must not be searched")

    monkeypatch.setattr(job_search, "search_jobs", fake_search)
    with TestClient(make_app()) as client:
        for q in ("   ", " a\t"):
            response = client.get("/jobs/search", params={"q": q})
            assert response.status_code == 422, q
            assert response.json()["code"] == "validation_error"


def test_filters_key_folds_case_only_as_far_as_the_search_does() -> None:
    same = [
        SearchFilters(city="Brno", tech=["SQL", "Python"]),
        SearchFilters(city="BRNO", tech=["python", "sql"]),
    ]
    assert filters_key(same[0]) == filters_key(same[1])
    # ILIKE and lower() keep ß apart from ss; casefold() would not, and serve one for the other.
    assert filters_key(SearchFilters(city="Straße")) != filters_key(SearchFilters(city="Strasse"))
    assert filters_key(SearchFilters(tech=["ß"])) != filters_key(SearchFilters(tech=["ss"]))


def test_filters_key_holds_the_deal_breakers_in_any_order_and_case() -> None:
    plain = filters_key(SearchFilters())
    nights = filters_key(SearchFilters(exclude=["Noční směny", "agentura"]))
    assert nights != plain
    assert nights == filters_key(SearchFilters(exclude=["AGENTURA", "noční směny"]))
    assert nights != filters_key(SearchFilters(exclude=["agentura"]))


@pytest.mark.parametrize("variable", ["SEARCH_CACHE_SIZE", "SEARCH_CACHE_MAX_MB"])
def test_search_cache_of_no_size_is_off(monkeypatch: pytest.MonkeyPatch, variable: str) -> None:
    monkeypatch.setenv(variable, "0")
    deps.get_settings.cache_clear()
    deps.get_search_cache.cache_clear()
    try:
        assert deps.get_search_cache().ttl_s == 0
    finally:
        monkeypatch.undo()
        deps.get_settings.cache_clear()
        deps.get_search_cache.cache_clear()
