from typing import Any

import pytest
from fakes import EmptySession

from jobmatcher.agent import tools as tools_module
from jobmatcher.agent.tools import Toolbox
from jobmatcher.search.embeddings import HashingEmbedder
from jobmatcher.search.hybrid import SearchFilters, SearchHit


def hit(job_id: int, location: str, remote_policy: str | None) -> SearchHit:
    return SearchHit(
        job_id=job_id,
        title="Python Developer",
        company="acme",
        location=location,
        url=f"https://jobs.example/{job_id}",
        seniority=None,
        years_required_min=None,
        remote_policy=remote_policy,
        snippet="Python backend.",
        score=0.03,
    )


JOBS = [
    hit(1, "Brno", "onsite"),
    hit(2, "Remote, Europe", "remote_region"),
    hit(3, "Ostrava", None),
    hit(4, "Brno", None),
]


def passes(job: SearchHit, filters: SearchFilters, strict: bool) -> bool:
    """search_jobs' filter contract for the two filters the split uses."""
    remote = (job.remote_policy or "").startswith("remote")
    if filters.city and filters.city not in (job.location or "") and (strict or not remote):
        return False
    if filters.remote_policy and job.remote_policy not in filters.remote_policy:
        return job.remote_policy is None and not strict
    return True


async def fake_search(
    session: object,
    embedder: object,
    query: str,
    filters: SearchFilters,
    k: int = 10,
    mode: str = "hybrid",
    strict: bool = False,
) -> list[SearchHit]:
    return [job for job in JOBS if passes(job, filters, strict)][:k]


@pytest.mark.parametrize("args", [{}, {"remote_policy": ["onsite", "remote_region"]}])
async def test_city_or_remote_leaves_out_jobs_elsewhere_without_a_work_mode(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Any]
) -> None:
    monkeypatch.setattr(tools_module, "search_jobs", fake_search)
    toolbox = Toolbox(EmptySession(), HashingEmbedder(8), None)  # type: ignore[arg-type]

    hits = await toolbox.call("search_jobs", {"query": "python", "city": "Brno", "k": 6, **args})

    assert [(h["job_id"], h["group"]) for h in hits] == [(1, "local"), (4, "local"), (2, "remote")]


async def test_city_or_remote_skips_the_remote_search_when_local_jobs_fill_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str | None, int]] = []

    async def recording_search(
        session: object, embedder: object, query: str, filters: SearchFilters, **kw: Any
    ) -> list[SearchHit]:
        calls.append((filters.city, kw["k"]))
        return await fake_search(session, embedder, query, filters, **kw)

    monkeypatch.setattr(tools_module, "search_jobs", recording_search)
    toolbox = Toolbox(EmptySession(), HashingEmbedder(8), None)  # type: ignore[arg-type]

    hits = await toolbox.call("search_jobs", {"query": "python", "city": "Brno", "k": 2})

    assert [(h["job_id"], h["group"]) for h in hits] == [(1, "local"), (4, "local")]
    assert calls == [("Brno", 2)]


async def test_city_or_remote_tops_up_with_remote_jobs_only_to_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tools_module, "search_jobs", fake_search)
    toolbox = Toolbox(EmptySession(), HashingEmbedder(8), None)  # type: ignore[arg-type]

    hits = await toolbox.call("search_jobs", {"query": "python", "city": "Brno", "k": 3})

    assert [(h["job_id"], h["group"]) for h in hits] == [(1, "local"), (4, "local"), (2, "remote")]
