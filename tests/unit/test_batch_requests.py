import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import BatchResults, RecordingLedger, succeeded
from sqlalchemy.ext.asyncio import async_sessionmaker

from jobmatcher.domain import JobFacts
from jobmatcher.errors import LLMError
from jobmatcher.ingest.batch_extract import (
    BatchExtraction,
    InFlight,
    PendingJob,
    affordable,
    batch_request,
    job_id_of,
    loop,
    outcome_of,
)
from jobmatcher.ingest.extraction import EXTRACTION_MAX_TOKENS
from jobmatcher.search.embeddings import HashingEmbedder


def test_batch_request_uses_compact_prompt_and_schema() -> None:
    job = PendingJob(7, "Dev", "Brno", "## About us\nWe are great.\n## Requirements\n- Go", b"h")
    request = batch_request(job, "claude-haiku-5-5", "low")
    params = request["params"]
    assert request["custom_id"] == "job-7"
    assert params["thinking"] == {"type": "disabled"}
    assert params["max_tokens"] == EXTRACTION_MAX_TOKENS
    assert "We are great" not in params["messages"][0]["content"]
    assert job_id_of(request["custom_id"]) == 7


@pytest.mark.parametrize(
    ("model", "effort", "thinking"),
    [
        ("claude-haiku-5-5", "high", {"type": "disabled"}),
        ("claude-haiku-5-5", "max", None),
        ("claude-sonnet-5-5", "low", None),
        ("claude-opus-5-5", "high", None),
    ],
)
def test_batch_request_turns_thinking_off_only_where_the_model_accepts_it(
    model: str, effort: str, thinking: dict[str, str] | None
) -> None:
    job = PendingJob(7, "Dev", "Brno", "Go", b"h")
    params = batch_request(job, model, effort)["params"]
    assert params.get("thinking") == thinking
    assert params["output_config"]["effort"] == effort


def test_batch_client_is_the_shared_one_with_the_configured_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobmatcher.config import Settings
    from jobmatcher.ingest import batch_extract
    from jobmatcher.ingest.batch_extract import build
    from jobmatcher.llm import anthropic_sdk

    monkeypatch.setattr(batch_extract, "get_embedder", lambda: HashingEmbedder(8))
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="anthropic",
        llm_api_key="key-batch",
        llm_model="claude-haiku-5-5",
        llm_timeout_s=45,
        llm_max_retries=3,
    )
    sdk = build(settings).sdk
    assert sdk is anthropic_sdk("key-batch", 45, 3, 5.0)
    assert (sdk.timeout.read, sdk.max_retries) == (45, 3)


def test_errored_result_has_no_facts() -> None:
    result = SimpleNamespace(custom_id="job-3", result=SimpleNamespace(type="errored"))
    outcome = outcome_of(result)
    assert (outcome.job_id, outcome.facts) == (3, None)


class SdkDown(Exception):
    pass


class NotFound(SdkDown):
    status_code = 404


class DownBatches:
    async def create(self, requests: list[dict[str, Any]]) -> Any:
        raise SdkDown("overloaded")


class AllowAll:
    async def headroom(self, purpose: str) -> float:
        return 100.0


DEV = PendingJob(1, "Dev", None, "Go", b"h")
OPS = PendingJob(2, "Ops", None, "Linux", b"h2")


class InMemory(BatchExtraction):
    """Pending jobs and submitted batches kept in memory, as the database keeps them; `store`
    outlives the instance, as the table outlives a process."""

    def __init__(
        self,
        batches: Any,
        jobs: list[PendingJob] | None = None,
        store: dict[str, InFlight] | None = None,
        ledger: RecordingLedger | None = None,
        model: str = "m",
    ) -> None:
        super().__init__(
            SimpleNamespace(messages=SimpleNamespace(batches=batches)),
            async_sessionmaker(),
            ledger or RecordingLedger(),  # type: ignore[arg-type]
            AllowAll(),  # type: ignore[arg-type]
            model,
            poll_interval_s=0,
            max_poll_failures=30,
            sdk_errors=(SdkDown,),
            embedder=HashingEmbedder(8),
        )
        self.jobs = [DEV] if jobs is None else jobs
        self.store: dict[str, InFlight] = {} if store is None else store
        self.done: list[int] = []

    async def pending_jobs(self, limit: int) -> list[PendingJob]:
        held = {job_id for batch in self.store.values() for job_id in batch.hashes}
        free = [job for job in self.jobs if job.id not in held and job.id not in self.done]
        return free[:limit]

    async def unfinished(self) -> list[InFlight]:
        return list(self.store.values())

    async def remember(self, batch: InFlight) -> None:
        self.store[batch.id] = batch

    async def forget(self, batch_id: str) -> None:
        self.store.pop(batch_id, None)

    async def mark(self, batch_id: str, job_id: int, content_hash: bytes, facts: JobFacts) -> int:
        del self.store[batch_id].hashes[job_id]
        self.done.append(job_id)
        return 1

    async def fail(self, batch_id: str, job_id: int, content_hash: bytes) -> None:
        del self.store[batch_id].hashes[job_id]
        self.done.append(job_id)

    async def bump_index_version(self) -> None:
        pass


async def test_sdk_error_is_raised_as_llm_error() -> None:
    with pytest.raises(LLMError):
        await InMemory(DownBatches()).run()


async def test_loop_survives_llm_error() -> None:
    await loop(InMemory(DownBatches()), limit=1, every_s=None)


@pytest.mark.parametrize(
    ("limit", "headroom", "per_job", "expected"),
    [
        (5000, 1.0, 0.25, 4),
        (3, 1.0, 0.25, 3),
        (5000, 0.2, 0.25, 0),
        (5000, 1.0, 0.0, 5000),
    ],
)
def test_affordable_trims_the_batch_to_the_remaining_budget(
    limit: int, headroom: float, per_job: float, expected: int
) -> None:
    assert affordable(limit, headroom, per_job) == expected


GOOD = (
    '{"sen": "senior", "yrs": 5, "rem": null, "city": null, "smin": null, "smax": null,'
    ' "cur": null, "ct": null, "tech": ["go"], "req": ["go"], "nice": [], "lang": []}'
)


class Batches:
    """Batches that end at once and answer each of their jobs with valid facts."""

    def __init__(self, held: dict[str, list[str]] | None = None) -> None:
        self.held = dict(held or {})
        self.created = 0
        self.polls = 0

    async def create(self, requests: list[dict[str, Any]]) -> Any:
        self.created += 1
        batch_id = f"batch_{self.created}"
        self.held[batch_id] = [r["custom_id"] for r in requests]
        return SimpleNamespace(id=batch_id)

    async def retrieve(self, batch_id: str) -> Any:
        self.polls += 1
        return SimpleNamespace(processing_status="ended")

    async def results(self, batch_id: str) -> BatchResults:
        return BatchResults([succeeded(custom_id, GOOD) for custom_id in self.held[batch_id]])


class FlakyPolls(Batches):
    """The batch is accepted, then one status poll fails before the batch ends."""

    async def retrieve(self, batch_id: str) -> Any:
        self.polls += 1
        if self.polls == 1:
            raise SdkDown("connection reset")
        return SimpleNamespace(processing_status="ended")


async def test_failed_poll_keeps_waiting_for_the_submitted_batch() -> None:
    batches = FlakyPolls()
    assert await InMemory(batches).run() == (1, 1)
    assert (batches.created, batches.polls) == (1, 2)


class StoppedWhilePolling(Batches):
    """The process is stopped (a deploy, an OOM kill) while the batch is processing."""

    def __init__(self) -> None:
        super().__init__()
        self.polling = asyncio.Event()

    async def retrieve(self, batch_id: str) -> Any:
        self.polling.set()
        await asyncio.Event().wait()


async def test_restart_resumes_the_submitted_batch_instead_of_paying_again() -> None:
    store: dict[str, InFlight] = {}
    before = StoppedWhilePolling()
    first = asyncio.create_task(InMemory(before, [DEV, OPS], store, model="haiku").run())
    await before.polling.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    after = Batches(held={"batch_1": ["job-1", "job-2"]})
    ledger = RecordingLedger()
    restarted = InMemory(after, [DEV, OPS], store, ledger, model="sonnet")

    assert await restarted.run() == (2, 2)
    assert after.created == 0
    assert restarted.done == [1, 2]
    assert store == {}
    assert [r["model"] for r in ledger.records] == ["haiku", "haiku"]


async def test_resumed_batch_skips_the_jobs_applied_before_the_restart() -> None:
    store = {"batch_1": InFlight("batch_1", "m", {2: b"h2"})}
    ledger = RecordingLedger()
    restarted = InMemory(Batches(held={"batch_1": ["job-1", "job-2"]}), [], store, ledger)

    assert await restarted.run() == (1, 1)
    assert restarted.done == [2]
    assert len(ledger.records) == 1


class OneGone(Batches):
    async def retrieve(self, batch_id: str) -> Any:
        if batch_id == "batch_old":
            raise NotFound("no such batch")
        return await super().retrieve(batch_id)


async def test_batch_that_no_longer_exists_is_dropped_and_its_jobs_submitted_again() -> None:
    store = {"batch_old": InFlight("batch_old", "m", {1: b"h"})}
    batches = OneGone()

    assert await InMemory(batches, [DEV], store).run() == (1, 2)
    assert batches.created == 1
    assert store == {}


class DownDatabase(InMemory):
    async def pending_jobs(self, limit: int) -> list[PendingJob]:
        raise OSError("connection refused")


async def test_loop_survives_a_database_outage() -> None:
    await loop(DownDatabase(SimpleNamespace()), limit=1, every_s=None)
