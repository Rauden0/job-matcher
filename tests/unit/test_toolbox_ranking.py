from typing import Any

import pytest

from jobmatcher.agent import tools
from jobmatcher.search.embeddings import HashingEmbedder
from jobmatcher.search.hybrid import SearchFilters, SearchHit


def hit(job_id: int) -> SearchHit:
    return SearchHit(
        job_id=job_id,
        title="Řidič",
        company="acme",
        location="Brno",
        url=f"https://jobs.example/{job_id}",
        seniority=None,
        years_required_min=None,
        remote_policy=None,
        snippet="",
        score=1.0,
    )


class Index:
    """`search_jobs` over fixed local (city) and remote job ids."""

    def __init__(self, local: list[int], remote: list[int]) -> None:
        self.local, self.remote = local, remote
        self.asked: list[tuple[str, int]] = []

    async def __call__(
        self, session: Any, embedder: Any, query: str, filters: SearchFilters, k: int, strict: bool
    ) -> list[SearchHit]:
        group = "local" if filters.city else "remote"
        self.asked.append((group, k))
        return [hit(i) for i in getattr(self, group)[:k]]


async def ranked(monkeypatch: pytest.MonkeyPatch, index: Index) -> list[tuple[int, str | None]]:
    monkeypatch.setattr(tools, "search_jobs", index)
    toolbox = tools.Toolbox(None, HashingEmbedder(8), None)  # type: ignore[arg-type]
    tagged = await toolbox._ranked("řidič", SearchFilters(city="Brno"), 4)
    return [(h.job_id, group) for h, group in tagged]


async def test_ranked_local_results_fill_k_skips_the_remote_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = Index(local=[1, 2, 3, 4, 5], remote=[9])

    assert await ranked(monkeypatch, index) == [(i, "local") for i in (1, 2, 3, 4)]
    assert index.asked == [("local", 4)]


async def test_ranked_few_local_results_are_topped_up_with_remote_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = Index(local=[1], remote=[1, 7, 8, 9])

    assert await ranked(monkeypatch, index) == [(1, "local")] + [(i, "remote") for i in (7, 8, 9)]
    assert index.asked == [("local", 4), ("remote", 4)]
