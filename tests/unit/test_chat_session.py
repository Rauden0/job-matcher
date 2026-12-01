import asyncio
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

import anyio
import pytest
from fakes import FakeToolbox, tool_use

from jobmatcher.agent import session as chat_session
from jobmatcher.agent.answers import Turn
from jobmatcher.agent.loop import AgentEvent, error_event
from jobmatcher.budget.limits import DuplicateGuard, StreamSlots, Ticket
from jobmatcher.errors import RateLimited
from jobmatcher.observability import UsageMeter
from jobmatcher.search.embeddings import HashingEmbedder


class StallingModel:
    """Asks for one search, then never answers; records whether its pending call was cancelled."""

    caches_prompts = False

    def __init__(self) -> None:
        self.calls = 0
        self.waiting = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def create_message(self, **_: Any) -> dict[str, Any]:
        self.calls += 1
        if self.calls == 1:
            return {"content": [tool_use("t1", "search_jobs", query="python")]}
        self.waiting.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        return {"content": [{"type": "text", "text": "too late"}]}


class FakeSession:
    def __init__(self) -> None:
        self.closed = False

    async def __aenter__(self) -> "FakeSession":
        return self

    async def __aexit__(self, *_: object) -> None:
        await asyncio.sleep(0)
        self.closed = True


def turn(
    monkeypatch: pytest.MonkeyPatch, model: StallingModel, session: FakeSession
) -> AsyncGenerator[AgentEvent]:
    monkeypatch.setattr(chat_session, "Toolbox", lambda *_: FakeToolbox())
    return chat_session.chat_events(
        model,  # type: ignore[arg-type]
        UsageMeter(),
        lambda: session,  # type: ignore[arg-type,return-value]
        HashingEmbedder(8),
        None,
        "python?",
        [],
        "",
    )


async def test_client_disconnect_cancels_the_llm_call_and_closes_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, session = StallingModel(), FakeSession()
    received: list[str] = []

    async def consume() -> None:
        async for event in turn(monkeypatch, model, session):
            received.append(event.type)

    # Starlette stops a streaming response on http.disconnect by cancelling a task group.
    async with anyio.create_task_group() as group:
        group.start_soon(consume)
        await model.waiting.wait()
        group.cancel_scope.cancel()

    assert received == ["tool_call", "tool_result"]
    assert model.cancelled.is_set()
    assert session.closed


async def test_closing_the_stream_mid_turn_cancels_the_llm_call_and_closes_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, session = StallingModel(), FakeSession()
    events = turn(monkeypatch, model, session)
    assert (await anext(events)).type == "tool_call"
    assert (await anext(events)).type == "tool_result"
    await model.waiting.wait()

    await events.aclose()

    assert model.cancelled.is_set()
    assert session.closed


class CountingGate:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.admitted = 0
        # Requests counted against the rate and not given back.
        self.counted = 0

    async def count(self, client_id: str) -> Ticket:
        self.counted += 1
        return Ticket("chat", client_id, datetime.now(UTC))

    async def uncount(self, ticket: Ticket) -> None:
        self.counted -= 1

    async def admit(self, ticket: Ticket) -> None:
        self.admitted += 1
        if self.error is not None:
            raise self.error


async def no_events() -> AsyncGenerator[AgentEvent]:
    return
    yield


def guards(gate: CountingGate, slots: StreamSlots) -> chat_session.ChatGuards:
    return chat_session.ChatGuards(gate, slots, DuplicateGuard(10), None, 60)


async def test_turn_refused_for_its_slot_is_not_counted_or_remembered() -> None:
    gate, slots = CountingGate(), StreamSlots(total=4, per_client=1, hold_s=60)
    held = slots.acquire("c")
    with pytest.raises(RateLimited, match="too many chats"):
        await chat_session.start_turn(guards(gate, slots), "c", Turn("q", None, "o", ""), no_events)
    held.release()

    events = await chat_session.start_turn(
        guards(gate, slots), "c", Turn("q", None, "o", ""), no_events
    )

    assert [e async for e in events] == []
    assert (gate.admitted, gate.counted) == (1, 1)
    assert len(slots) == 0


@pytest.mark.parametrize(
    "error", [RateLimited("daily_tokens", "slow down", 5), OSError("ledger down")]
)
async def test_turn_refused_by_the_gate_releases_its_slot_and_is_not_counted(
    error: Exception,
) -> None:
    gate = CountingGate(error)
    slots = StreamSlots(total=4, per_client=1, hold_s=60)
    with pytest.raises(type(error)):
        await chat_session.start_turn(guards(gate, slots), "c", Turn("q", None, "o", ""), no_events)
    assert len(slots) == 0
    assert gate.counted == 0


class RefusingGate(CountingGate):
    async def count(self, client_id: str) -> Ticket:
        raise RateLimited("rate_chat", "too many requests", 60)


class UnreachableAnswers:
    async def lookup(self, turn: Turn) -> tuple[bytes | None, list[AgentEvent] | None]:
        raise AssertionError("looked up before the rate limit")

    async def store(self, key: bytes, turn: Turn, events: list[AgentEvent]) -> None: ...


async def test_turn_over_its_rate_is_refused_before_the_cache_lookup() -> None:
    slots = StreamSlots(total=4, per_client=1, hold_s=60)
    turn_guards = chat_session.ChatGuards(
        RefusingGate(), slots, DuplicateGuard(10), UnreachableAnswers(), 60
    )
    turn = Turn("q", None, "o", "", model="m")

    with pytest.raises(RateLimited, match="too many requests"):
        await chat_session.start_turn(turn_guards, "c", turn, no_events)


async def failing_events() -> AsyncGenerator[AgentEvent]:
    yield AgentEvent("error", {"message": "boom"})


async def slow_events() -> AsyncGenerator[AgentEvent]:
    await asyncio.sleep(10)
    yield AgentEvent("answer", {"text": "late"})


async def answering_events() -> AsyncGenerator[AgentEvent]:
    yield AgentEvent("answer", {"text": "hi"})


async def test_turn_ending_with_an_error_is_not_remembered_as_a_duplicate() -> None:
    gate, slots = CountingGate(), StreamSlots(total=4, per_client=1, hold_s=60)
    turn_guards = guards(gate, slots)
    turn = Turn("q", None, "o", "")
    events = await chat_session.start_turn(turn_guards, "c", turn, failing_events)
    assert [e.type async for e in events] == ["error"]

    events = await chat_session.start_turn(turn_guards, "c", turn, answering_events)
    assert [e.type async for e in events] == ["answer"]
    with pytest.raises(RateLimited, match="just sent"):
        await chat_session.start_turn(turn_guards, "c", turn, no_events)


async def test_turn_whose_client_went_away_is_forgotten_and_frees_its_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate, slots = CountingGate(), StreamSlots(total=4, per_client=1, hold_s=60)
    turn_guards = guards(gate, slots)
    model, session = StallingModel(), FakeSession()
    question = Turn("python?", None, "o", "")
    events = await chat_session.start_turn(
        turn_guards, "c", question, lambda: turn(monkeypatch, model, session)
    )
    assert (await anext(events)).type == "tool_call"

    await events.aclose()  # type: ignore[attr-defined]

    assert len(slots) == 0
    again = await chat_session.start_turn(turn_guards, "c", question, answering_events)
    assert [e.type async for e in again] == ["answer"]


async def test_duplicate_is_refused_before_it_counts_against_the_limits() -> None:
    gate, slots = CountingGate(), StreamSlots(total=4, per_client=2, hold_s=60)
    turn_guards = guards(gate, slots)
    question = Turn("q", None, "o", "")
    events = await chat_session.start_turn(turn_guards, "c", question, answering_events)
    with pytest.raises(RateLimited, match="just sent"):
        await chat_session.start_turn(turn_guards, "c", question, answering_events)
    assert (gate.admitted, gate.counted) == (1, 1)
    assert [e.type async for e in events] == ["answer"]


async def test_turn_refused_by_the_gate_is_not_remembered_as_a_duplicate() -> None:
    gate = CountingGate(RateLimited("rate_limited", "slow down", 5))
    slots = StreamSlots(total=4, per_client=1, hold_s=60)
    turn_guards = guards(gate, slots)
    question = Turn("q", None, "o", "")
    with pytest.raises(RateLimited, match="slow down"):
        await chat_session.start_turn(turn_guards, "c", question, no_events)
    gate.error = None
    events = await chat_session.start_turn(turn_guards, "c", question, answering_events)
    assert [e.type async for e in events] == ["answer"]


async def test_timed_out_turn_is_not_remembered_as_a_duplicate() -> None:
    gate, slots = CountingGate(), StreamSlots(total=4, per_client=1, hold_s=60)
    turn_guards = chat_session.ChatGuards(gate, slots, DuplicateGuard(10), None, 0.01)
    turn = Turn("q", None, "o", "")
    events = await chat_session.start_turn(turn_guards, "c", turn, slow_events)
    assert [e.type async for e in events] == ["error"]

    events = await chat_session.start_turn(turn_guards, "c", turn, no_events)
    assert [e async for e in events] == []


async def test_deadline_passes_events_through_and_ends_a_slow_turn_with_an_error() -> None:
    closed = asyncio.Event()

    async def slow() -> AsyncGenerator[AgentEvent]:
        try:
            yield AgentEvent("tool_call", {"name": "search_jobs", "input": {}})
            await asyncio.sleep(10)
            yield AgentEvent("answer", {"text": "late"})
        finally:
            closed.set()

    events = [e async for e in chat_session.with_deadline(slow(), timeout_s=0.05)]

    assert [e.type for e in events] == ["tool_call", "error"]
    assert events[-1].data == error_event(chat_session.TIMEOUT_MESSAGE).data
    assert closed.is_set()


async def test_deadline_lets_a_quick_turn_finish() -> None:
    async def quick() -> AsyncGenerator[AgentEvent]:
        yield AgentEvent("answer", {"text": "ok"})

    events = [e async for e in chat_session.with_deadline(quick(), timeout_s=5)]

    assert [e.type for e in events] == ["answer"]
