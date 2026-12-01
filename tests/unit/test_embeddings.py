import math
import sys
from pathlib import Path
from types import ModuleType

import pytest

from jobmatcher.config import Settings
from jobmatcher.search.embeddings import (
    PINNED_REVISIONS,
    CachedEmbedder,
    E5Embedder,
    HashingEmbedder,
)

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


@pytest.mark.asyncio
async def test_hashing_embedder_is_normalized_and_deterministic() -> None:
    embedder = HashingEmbedder(dim=64)
    [a, b] = await embedder.embed_documents(["Python backend", "python  BACKEND"])
    assert a == b
    assert math.isclose(sum(x * x for x in a), 1.0)


@pytest.mark.asyncio
async def test_hashing_embedder_similarity_follows_overlap() -> None:
    embedder = HashingEmbedder(dim=256)
    query = await embedder.embed_query("python postgresql rabbitmq")
    close, far = await embedder.embed_documents(
        ["python developer postgresql rabbitmq docker", "marketing manager sales"]
    )

    def cosine(u: list[float], v: list[float]) -> float:
        return sum(x * y for x, y in zip(u, v, strict=True))

    assert cosine(query, close) > cosine(query, far)


class FakeSentenceTransformer:
    def __init__(self, model_name: str, revision: str | None = None) -> None:
        self.model_name = model_name
        self.revision = revision

    def get_sentence_embedding_dimension(self) -> int:
        return 768


@pytest.fixture
def fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_e5_embedder_rejects_a_model_with_another_dimension(
    fake_sentence_transformers: None,
) -> None:
    with pytest.raises(ValueError, match="768-dimensional"):
        E5Embedder("intfloat/multilingual-e5-base", 384)
    assert E5Embedder("intfloat/multilingual-e5-base", 768).dim == 768


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=16)
        self.queries: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return await super().embed_query(text)


async def test_cached_embedder_encodes_a_repeated_query_once() -> None:
    inner = CountingEmbedder()
    embedder = CachedEmbedder(inner, max_entries=2)
    first = await embedder.embed_query("python  Brno ")
    again = await embedder.embed_query("python Brno")
    assert first == again
    assert inner.queries == ["python Brno"]
    assert (embedder.dim, embedder.model_name) == (16, "hashing-16")


async def test_cached_embedder_evicts_the_least_recently_used_query() -> None:
    inner = CountingEmbedder()
    embedder = CachedEmbedder(inner, max_entries=2)
    for query in ("a", "b", "a", "c", "a", "b"):
        await embedder.embed_query(query)
    assert inner.queries == ["a", "b", "c", "b"]


async def test_cached_embedder_passes_documents_through() -> None:
    inner = CountingEmbedder()
    embedder = CachedEmbedder(inner, max_entries=2)
    assert await embedder.embed_documents(["x"]) == await inner.embed_documents(["x"])
    assert inner.queries == []


async def test_cached_embedder_keeps_float32_vectors_and_returns_lists() -> None:
    inner = CountingEmbedder()
    embedder = CachedEmbedder(inner, max_entries=2)
    first = await embedder.embed_query("python")
    [expected] = await inner.embed_documents(["python"])
    assert isinstance(first, list)
    assert first == pytest.approx(expected, rel=1e-6)
    assert await embedder.embed_query("python") == first


@pytest.mark.parametrize(
    ("model", "override", "revision"),
    [
        (DEFAULT_MODEL, "", PINNED_REVISIONS[DEFAULT_MODEL]),
        (DEFAULT_MODEL, "abc123", "abc123"),
        ("intfloat/multilingual-e5-base", "", None),
    ],
)
def test_e5_embedder_loads_a_pinned_revision(
    fake_sentence_transformers: None, model: str, override: str, revision: str | None
) -> None:
    embedder = E5Embedder(model, 768, override)  # the fake's dimension
    assert embedder._model.revision == revision  # type: ignore[attr-defined]


def test_the_image_holds_the_default_model_at_the_pinned_revision() -> None:
    dockerfile = (Path(__file__).parents[2] / "Dockerfile").read_text(encoding="utf-8")
    assert Settings.model_fields["embedding_model"].default == DEFAULT_MODEL
    expected = {
        f"ARG EMBEDDING_MODEL={DEFAULT_MODEL}",
        f"ARG EMBEDDING_REVISION={PINNED_REVISIONS[DEFAULT_MODEL]}",
        "ENV HF_HUB_OFFLINE=1",
    }
    assert expected <= set(dockerfile.splitlines())
