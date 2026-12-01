import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from typing import Any

import anyio
import httpx
import pytest
from fakes import (
    FakeToolbox,
    RecordingLedger,
    ScriptedModel,
    ScriptedSdk,
    StallingSdk,
    no_session,
    tool_use,
)
from prometheus_client import REGISTRY

from jobmatcher.agent import session as chat_session
from jobmatcher.agent.loop import AgentEvent
from jobmatcher.budget.pricing import TokenUsage, cost_usd
from jobmatcher.llm import AnthropicClient, OpenAICompatClient, estimate_usage
from jobmatcher.observability import UsageMeter
from jobmatcher.search.embeddings import HashingEmbedder

SCRIPTED_USAGE = TokenUsage(100, 20, 900, 50)


class StallingModel(ScriptedModel):
    """Answers from its script, then never answers: the next call stays pending until it is
    cancelled."""

    def __init__(self, *responses: list[dict[str, Any]]) -> None:
        super().__init__(*responses)
        self.waiting = asyncio.Event()

    async def create_message(self, **kwargs: Any) -> dict[str, Any]:
        if self.responses:
            return await super().create_message(**kwargs)
        self.calls.append(kwargs)
        self.waiting.set()
        await asyncio.Event().wait()
        raise AssertionError("a stalled call never answers")


def chat_client(model: StallingModel, ledger: RecordingLedger) -> AnthropicClient:
    return AnthropicClient(
        "key",
        "claude-haiku-5-5",
        purpose="chat",
        client_id="client-1",
        ledger=ledger,  # type: ignore[arg-type]
        sdk=ScriptedSdk(model),
    )


def chat_turn(
    monkeypatch: pytest.MonkeyPatch, model: StallingModel, ledger: RecordingLedger
) -> AsyncGenerator[AgentEvent]:
    monkeypatch.setattr(chat_session, "Toolbox", lambda *_: FakeToolbox())
    return chat_session.chat_events(
        chat_client(model, ledger),
        UsageMeter(),
        no_session,  # type: ignore[arg-type]
        HashingEmbedder(8),
        None,
        "python?",
        [],
        "",
    )


def assert_estimated(record: dict[str, Any], max_tokens: int) -> None:
    assert record["estimated"] is True
    usage = record["usage"]
    assert usage.output_tokens == max_tokens
    assert usage.input_tokens > 0
    assert usage.cache_read_tokens == usage.cache_write_tokens == 0


async def test_client_disconnect_mid_call_charges_the_call_at_an_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = StallingModel([tool_use("t1", "search_jobs", query="python")])
    ledger = RecordingLedger()

    async def consume() -> None:
        async for _ in chat_turn(monkeypatch, model, ledger):
            pass

    # Starlette stops a streaming response on http.disconnect by cancelling a task group.
    async with anyio.create_task_group() as group:
        group.start_soon(consume)
        await model.waiting.wait()
        group.cancel_scope.cancel()

    answered, cancelled = ledger.records
    assert answered["usage"] == SCRIPTED_USAGE
    assert (cancelled["purpose"], cancelled["client_id"]) == ("chat", "client-1")
    assert_estimated(cancelled, max_tokens=4096)


async def test_chat_deadline_mid_call_charges_the_call_at_an_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, ledger = StallingModel(), RecordingLedger()

    events = chat_session.with_deadline(chat_turn(monkeypatch, model, ledger), timeout_s=0.05)
    received = [event async for event in events]

    assert received[-1].data["message"] == chat_session.TIMEOUT_MESSAGE
    (cancelled,) = ledger.records
    assert cancelled["client_id"] == "client-1"
    assert_estimated(cancelled, max_tokens=4096)


async def cancel_when_waiting(call: asyncio.Task[Any], waiting: asyncio.Event) -> None:
    await waiting.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call


async def test_cancelled_extraction_is_charged_at_its_max_tokens() -> None:
    sdk, ledger = StallingSdk(), RecordingLedger()
    llm = AnthropicClient("key", "claude-haiku-5-5", ledger=ledger, sdk=sdk)  # type: ignore[arg-type]

    call = asyncio.create_task(llm.complete_json(system="s", user="u" * 3000, schema={}))
    await cancel_when_waiting(call, sdk.waiting)

    (cancelled,) = ledger.records
    assert cancelled["purpose"] == "extraction"
    assert_estimated(cancelled, max_tokens=512)
    assert cancelled["usage"].input_tokens >= 1000  # the 3,000-character prompt


async def test_cancelled_openai_compatible_call_is_charged_at_an_estimate() -> None:
    waiting = asyncio.Event()

    async def stall(_: httpx.Request) -> httpx.Response:
        waiting.set()
        await asyncio.Event().wait()
        raise AssertionError("a stalled call never answers")

    ledger = RecordingLedger()
    llm = OpenAICompatClient(
        "http://groq/v1",
        "openai/gpt-oss-20b",
        purpose="chat",
        client_id="client-1",
        ledger=ledger,  # type: ignore[arg-type]
        http=httpx.AsyncClient(base_url="http://groq/v1", transport=httpx.MockTransport(stall)),
    )

    call = asyncio.create_task(llm.create_message(system="s", messages=[], tools=[]))
    await cancel_when_waiting(call, waiting)

    (cancelled,) = ledger.records
    assert cancelled["client_id"] == "client-1"
    assert_estimated(cancelled, max_tokens=4096)


def stalling_anthropic(ledger: RecordingLedger) -> tuple[Any, asyncio.Event]:
    sdk = StallingSdk()
    llm = AnthropicClient("key", "claude-haiku-5-5", ledger=ledger, sdk=sdk)  # type: ignore[arg-type]
    return llm, sdk.waiting


def stalling_groq(ledger: RecordingLedger) -> tuple[Any, asyncio.Event]:
    waiting = asyncio.Event()

    async def stall(_: httpx.Request) -> httpx.Response:
        waiting.set()
        await asyncio.Event().wait()
        raise AssertionError("a stalled call never answers")

    http = httpx.AsyncClient(base_url="http://groq/v1", transport=httpx.MockTransport(stall))
    llm = OpenAICompatClient(
        "http://groq/v1",
        "openai/gpt-oss-20b",
        ledger=ledger,  # type: ignore[arg-type]
        http=http,
    )
    return llm, waiting


def metric(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.mark.parametrize("stalling", [stalling_anthropic, stalling_groq])
async def test_the_estimate_of_a_cancelled_call_reaches_the_token_and_cost_metrics(
    stalling: Callable[[RecordingLedger], tuple[Any, asyncio.Event]],
) -> None:
    ledger = RecordingLedger()
    llm, waiting = stalling(ledger)
    labels = {"purpose": "extraction", "model": llm.model}
    cost = metric("jobmatcher_llm_cost_usd_total", **labels)
    output = metric("jobmatcher_llm_tokens_total", **labels, kind="output")

    call = asyncio.create_task(llm.complete_json(system="s", user="u" * 300, schema={}))
    await cancel_when_waiting(call, waiting)

    (cancelled,) = ledger.records
    charged = cost_usd(llm.model, cancelled["usage"])
    assert charged > 0
    assert metric("jobmatcher_llm_cost_usd_total", **labels) == pytest.approx(cost + charged)
    assert metric("jobmatcher_llm_tokens_total", **labels, kind="output") == output + 512


class SlowLedger(RecordingLedger):
    """Holds each write until released, so a cancel can arrive while one is in flight."""

    def __init__(self) -> None:
        super().__init__()
        self.writing = asyncio.Event()
        self.release = asyncio.Event()
        self.written = asyncio.Event()

    async def record(self, **entry: Any) -> float:
        self.writing.set()
        await self.release.wait()
        await super().record(**entry)
        self.written.set()
        return 0.0

    async def wait_written(self) -> None:
        async with asyncio.timeout(5):
            await self.written.wait()


async def test_cancel_during_the_usage_write_does_not_stop_the_write() -> None:
    ledger = SlowLedger()
    sdk = ScriptedSdk(ScriptedModel([{"type": "text", "text": "ok"}]))
    llm = AnthropicClient("key", "claude-haiku-5-5", ledger=ledger, sdk=sdk)  # type: ignore[arg-type]

    call = asyncio.create_task(llm.create_message(system="s", messages=[], tools=[]))
    await cancel_when_waiting(call, ledger.writing)
    ledger.release.set()
    await ledger.wait_written()

    assert [r["usage"] for r in ledger.records] == [SCRIPTED_USAGE]


async def test_estimate_is_written_inside_a_cancelled_anyio_scope() -> None:
    """An anyio scope cancels every await inside it, the shielded write's wait included."""
    sdk, ledger = StallingSdk(), SlowLedger()
    llm = AnthropicClient("key", "claude-haiku-5-5", ledger=ledger, sdk=sdk)  # type: ignore[arg-type]

    async with anyio.create_task_group() as group:
        group.start_soon(
            lambda: llm.complete_json(system="s", user="u", schema={}, max_tokens=1024)
        )
        await sdk.waiting.wait()
        group.cancel_scope.cancel()
    ledger.release.set()
    await ledger.wait_written()

    (cancelled,) = ledger.records
    assert_estimated(cancelled, max_tokens=1024)


def test_estimate_counts_the_whole_request_and_max_tokens_of_output() -> None:
    request = {
        "max_tokens": 700,
        "system": "s" * 300,
        "messages": [{"role": "user", "content": "Hledám práci řidiče v Brně " * 20}],
    }
    usage = estimate_usage(request, chars_per_token=3)
    assert usage.output_tokens == 700
    assert len(json.dumps(request, ensure_ascii=False)) / 4 < usage.input_tokens
