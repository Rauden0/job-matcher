import logging

import pytest
from prometheus_client import REGISTRY

from jobmatcher.domain import JobFacts
from jobmatcher.ingest.extraction import extracted_columns
from jobmatcher.ingest.extraction_retry import note_failure

EXHAUSTED = "jobmatcher_extraction_retries_exhausted_total"


def exhausted() -> float:
    return REGISTRY.get_sample_value(EXHAUSTED) or 0.0


def test_failure_below_the_cap_is_not_counted_as_exhausted() -> None:
    before = exhausted()
    note_failure(1, 2, max_attempts=3)
    assert exhausted() == before


def test_failure_reaching_the_cap_is_counted_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    before = exhausted()
    with caplog.at_level(logging.WARNING):
        note_failure(1, 3, max_attempts=3)
    assert exhausted() == before + 1
    assert any(getattr(r, "event", None) == "extraction_retries_exhausted" for r in caplog.records)


def test_successful_extraction_clears_the_retry_state() -> None:
    columns = extracted_columns(JobFacts())
    assert (columns["extraction_attempts"], columns["extraction_retry_at"]) == (0, None)
