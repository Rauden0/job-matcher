import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.exc import DBAPIError

from jobmatcher.api.main import create_app
from jobmatcher.db import repository
from jobmatcher.db.models import EMBEDDING_DIM
from jobmatcher.domain import (
    MAX_DESCRIPTION_CHARS,
    MAX_DESCRIPTION_HTML_CHARS,
    MAX_KEY_CHARS,
    MAX_NAME_CHARS,
    MAX_URL_CHARS,
    RawPosting,
    SourceCrawled,
)
from jobmatcher.errors import PostingRejected
from jobmatcher.heuristics import HeuristicExtractor
from jobmatcher.ingest import indexer as indexer_module
from jobmatcher.ingest.chunking import MAX_CHUNKS, chunk_posting
from jobmatcher.ingest.indexer import Indexer, description_text
from jobmatcher.ingest.normalize import html_to_text
from jobmatcher.ingest.pipeline import get_indexer
from jobmatcher.search.embeddings import HashingEmbedder

POSTING: dict[str, Any] = {
    "kind": "greenhouse",
    "company": "acme",
    "external_id": "1",
    "url": "https://example.com/1",
    "title": "Python Developer",
    "location": "Brno",
    "description_html": "<p>Python</p>",
}


@pytest.mark.parametrize(
    ("field", "limit"),
    [
        ("kind", MAX_KEY_CHARS),
        ("external_id", MAX_KEY_CHARS),
        ("company", MAX_NAME_CHARS),
        ("source", MAX_NAME_CHARS),
        ("title", MAX_NAME_CHARS),
        ("url", MAX_URL_CHARS),
    ],
)
def test_posting_keys_and_links_past_their_bound_are_refused(field: str, limit: int) -> None:
    RawPosting.model_validate({**POSTING, field: "x" * limit})
    with pytest.raises(ValidationError):
        RawPosting.model_validate({**POSTING, field: "x" * (limit + 1)})


def test_posting_free_text_is_cut_to_its_bound() -> None:
    posting = RawPosting.model_validate(
        {
            **POSTING,
            "location": "Brno, " * 1000,
            "description_html": "<p>" + "x" * MAX_DESCRIPTION_HTML_CHARS + "</p>",
        }
    )
    assert posting.location is not None and len(posting.location) == MAX_NAME_CHARS
    assert len(posting.description_html) == MAX_DESCRIPTION_HTML_CHARS


def test_listing_drops_ids_no_posting_can_have() -> None:
    listing = SourceCrawled(
        kind="jobscz", source="jobs.cz", external_ids=["1", "x" * 5000], complete=True
    )
    assert listing.external_ids == ["1"]
    with pytest.raises(ValidationError):
        SourceCrawled(kind="jobscz", source="s" * 5000, external_ids=[], complete=True)


def test_over_long_title_is_a_422_not_a_retry() -> None:
    app = create_app()
    app.dependency_overrides[get_indexer] = lambda: refusing_indexer("08006")
    response = TestClient(app).post("/ingest/postings", json={**POSTING, "title": "x" * 3000})
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_description_text_is_capped() -> None:
    html = "<p>" + "slovo " * MAX_DESCRIPTION_CHARS + "</p>"
    assert len(description_text(html)) == MAX_DESCRIPTION_CHARS


def test_many_tiny_headings_make_a_bounded_number_of_chunks() -> None:
    text = html_to_text("<p>ab:</p>" * 100_000)
    chunks = chunk_posting("T", "C", text)
    assert len(chunks) < MAX_CHUNKS
    assert [c.ord for c in chunks] == list(range(len(chunks)))


def test_alternating_sections_stop_at_the_chunk_cap() -> None:
    text = "Požadujeme:\n- python\nNáplň práce:\n- vývoj\n" * 500
    assert len(chunk_posting("T", "C", text)) == MAX_CHUNKS - 1


def test_neighbouring_sections_of_one_kind_share_a_chunk() -> None:
    text = "Requirements:\n- Python\nMust have:\n- SQL\nYour role:\n- APIs"
    chunks = chunk_posting("T", "C", text)
    assert [c.section for c in chunks] == ["requirements", "responsibilities"]
    assert "Python" in chunks[0].content and "SQL" in chunks[0].content


class _PgError(Exception):
    def __init__(self, sqlstate: str) -> None:
        super().__init__(f"sqlstate {sqlstate}")
        self.sqlstate = sqlstate


class _RefusingSession:
    """Any statement fails the way asyncpg reports a server error through SQLAlchemy."""

    def __init__(self, sqlstate: str) -> None:
        self.sqlstate = sqlstate

    async def __aenter__(self) -> "_RefusingSession":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def begin(self) -> "_RefusingSession":
        return self

    async def execute(self, *_: object, **__: object) -> None:
        raise DBAPIError("INSERT INTO source ...", None, _PgError(self.sqlstate))


def refusing_indexer(sqlstate: str) -> Indexer:
    return Indexer(
        lambda: _RefusingSession(sqlstate),  # type: ignore[arg-type, return-value]
        HeuristicExtractor(),
        HashingEmbedder(EMBEDDING_DIM),
    )


@pytest.mark.parametrize(
    "sqlstate",
    [
        "54000",  # index row size exceeds btree maximum
        "22001",  # string data right truncation
        "22003",  # numeric value out of range
    ],
)
async def test_database_refusing_the_content_rejects_the_posting(sqlstate: str) -> None:
    with pytest.raises(PostingRejected):
        await refusing_indexer(sqlstate).index(RawPosting.model_validate(POSTING))


@pytest.mark.parametrize("sqlstate", ["08006", "40001", "57P01", "53300"])
async def test_transient_database_errors_are_not_a_rejection(sqlstate: str) -> None:
    with pytest.raises(DBAPIError):
        await refusing_indexer(sqlstate).index(RawPosting.model_validate(POSTING))


def ingest(sqlstate: str) -> Any:
    app = create_app()
    app.dependency_overrides[get_indexer] = lambda: refusing_indexer(sqlstate)
    return TestClient(app).post("/ingest/postings", json=POSTING)


def test_posting_the_database_cannot_store_is_a_422() -> None:
    response = ingest("54000")
    assert response.status_code == 422
    assert response.json()["code"] == "posting_rejected"
    assert "retry-after" not in response.headers
    assert "sqlstate" not in response.text


def test_database_outage_is_still_a_503() -> None:
    response = ingest("08006")
    assert response.status_code == 503
    assert response.json()["code"] == "ingest_unavailable"


class _Session:
    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def begin(self) -> "_Session":
        return self


def upsert_refused(monkeypatch: pytest.MonkeyPatch, sqlstate: str) -> Indexer:
    """A new posting whose job row the database refuses, as an over-long key would be."""

    async def source_id(*_: object) -> int:
        return 1

    async def no_job(*_: object) -> None:
        return None

    async def refuse(*_: object, **__: object) -> int:
        raise DBAPIError("INSERT INTO job ...", None, _PgError(sqlstate))

    monkeypatch.setattr(repository, "get_or_create_source", source_id)
    monkeypatch.setattr(repository, "find_job", no_job)
    monkeypatch.setattr(repository, "upsert_job", refuse)
    return Indexer(
        _Session,  # type: ignore[arg-type]
        HeuristicExtractor(),
        HashingEmbedder(EMBEDDING_DIM),
    )


async def test_job_row_past_the_index_limit_rejects_the_posting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(PostingRejected):
        await upsert_refused(monkeypatch, "54000").index(RawPosting.model_validate(POSTING))


async def test_html_and_chunking_run_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    on_loop: dict[str, bool] = {}

    def recording(name: str, real: Any) -> Any:
        def wrapper(*args: Any) -> Any:
            on_loop[name] = threading.current_thread() is threading.main_thread()
            return real(*args)

        return wrapper

    monkeypatch.setattr(
        indexer_module, "description_text", recording("text", indexer_module.description_text)
    )
    monkeypatch.setattr(
        indexer_module, "chunk_posting", recording("chunks", indexer_module.chunk_posting)
    )

    with pytest.raises(PostingRejected):
        await upsert_refused(monkeypatch, "54000").index(RawPosting.model_validate(POSTING))

    assert on_loop == {"text": False, "chunks": False}
