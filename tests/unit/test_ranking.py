from pathlib import Path

import pytest
import yaml
from ranking import hit_at_k, recall_at_k, reciprocal_rank

from jobmatcher.db.models import EMBEDDING_DIM
from jobmatcher.search.embeddings import CachedEmbedder, HashingEmbedder

EVAL = Path(__file__).parents[2] / "eval"


def test_metrics() -> None:
    ranked = ["a", "b", "c", "d"]
    assert hit_at_k(ranked, {"c"}, 2) == 0.0
    assert hit_at_k(ranked, {"c"}, 3) == 1.0
    assert recall_at_k(ranked, {"a", "z"}, 10) == 0.5
    assert reciprocal_rank(ranked, {"b", "d"}) == 0.5
    assert reciprocal_rank(ranked, {"z"}) == 0.0


def test_golden_set_references_existing_fixtures() -> None:
    postings = yaml.safe_load((EVAL / "fixtures" / "postings.yaml").read_text("utf-8"))
    ids = {p["id"] for p in postings}
    golden = yaml.safe_load((EVAL / "golden.yaml").read_text("utf-8"))
    for case in golden:
        assert set(case["relevant"]) <= ids, case["query"]


def test_retrieval_gate_refuses_the_cached_hashing_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import run_retrieval

    fallback = CachedEmbedder(HashingEmbedder(EMBEDDING_DIM), max_entries=4)
    monkeypatch.setattr(run_retrieval, "get_embedder", lambda: fallback)
    with pytest.raises(SystemExit, match="sentence-transformers"):
        run_retrieval.retrieval_embedder(hashing=False, gated=True)
    assert run_retrieval.retrieval_embedder(hashing=False, gated=False) is fallback
