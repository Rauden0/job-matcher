import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from jobmatcher.domain import EventEnvelope, JobChanged, JobClosed, RawPosting, SourceCrawled

CONTRACTS = Path(__file__).parents[2] / "contracts"
SCHEMAS: dict[str, type[BaseModel]] = {
    "job.discovered.json": RawPosting,
    "source.crawled.json": SourceCrawled,
    "job.created.json": EventEnvelope[JobChanged],
    "job.updated.json": EventEnvelope[JobChanged],
    "job.closed.json": EventEnvelope[JobClosed],
}


def rendered(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False) + "\n"


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_committed_schema_matches_model(name: str) -> None:
    path = CONTRACTS / name
    if os.environ.get("UPDATE_CONTRACTS"):
        path.write_text(rendered(SCHEMAS[name]), encoding="utf-8")
    assert path.read_text(encoding="utf-8") == rendered(SCHEMAS[name]), (
        f"{name} drifted from the model; run UPDATE_CONTRACTS=1 pytest {__file__}"
    )


def test_v0_posting_without_envelope_fields_still_parses() -> None:
    posting = RawPosting.model_validate_json(
        '{"kind": "greenhouse", "company": "acme", "external_id": "1", "url": "https://x",'
        ' "title": "Dev", "location": null, "description_html": "<p>x</p>"}'
    )
    assert (posting.schema_version, posting.event_id, posting.crawled_at) == (1, None, None)


def test_unknown_fields_are_ignored_and_naive_crawled_at_is_utc() -> None:
    event = SourceCrawled.model_validate(
        {
            "kind": "greenhouse",
            "source": "acme",
            "external_ids": [],
            "complete": True,
            "schema_version": 2,
            "crawled_at": "2026-11-27T10:00:00",
            "added_later": "x",
        }
    )
    assert event.schema_version == 2
    assert event.crawled_at == datetime(2026, 11, 27, 10, tzinfo=UTC)


def test_crawled_at_in_the_future_is_clamped_to_now() -> None:
    ahead = datetime.now(UTC) + timedelta(hours=2)
    slightly_ahead = datetime.now(UTC) + timedelta(minutes=1)
    clamped = SourceCrawled(kind="k", source="s", external_ids=[], complete=True, crawled_at=ahead)
    kept = SourceCrawled(
        kind="k", source="s", external_ids=[], complete=True, crawled_at=slightly_ahead
    )
    assert clamped.crawled_at is not None and clamped.crawled_at < ahead - timedelta(hours=1)
    assert kept.crawled_at == slightly_ahead


def test_listing_without_scope_is_scoped_to_its_source() -> None:
    old = SourceCrawled(kind="jobscz", source="jobs.cz", external_ids=[], complete=True)
    scoped = old.model_copy(update={"scope": "jobscz-lekar-brno"})
    assert old.scope is None and old.listing_scope == "jobs.cz"
    assert scoped.listing_scope == "jobscz-lekar-brno"


def test_listing_scope_must_not_be_empty() -> None:
    with pytest.raises(ValidationError):
        SourceCrawled.model_validate(
            {
                "kind": "jobscz",
                "source": "jobs.cz",
                "scope": "",
                "external_ids": [],
                "complete": True,
            }
        )
