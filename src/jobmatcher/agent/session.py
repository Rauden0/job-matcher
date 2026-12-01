import asyncio
import contextlib
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import anyio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher import metrics, telemetry
from jobmatcher.agent.answers import AnswerCache, Flights, Turn, landing, recording, replay
from jobmatcher.agent.loop import TIMEOUT_MESSAGE, AgentEvent, error_event, run_agent
from jobmatcher.agent.tools import Toolbox
from jobmatcher.budget.limits import DuplicateGuard, Slot, StreamSlots, Ticket
from jobmatcher.llm import LLMClient
from jobmatcher.logs import get_logger
from jobmatcher.observability import Stopwatch, UsageMeter, request_id_var
from jobmatcher.search.embeddings import Embedder

log = get_logger(__name__)


async def chat_events(
    llm: LLMClient,
    meter: UsageMeter,
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    cv_id: uuid.UUID | None,
    message: str,
    history: list[dict[str, Any]],
    profile_summary: str,
    edits: str = "",
) -> AsyncGenerator[AgentEvent]:
    """Runs one chat turn in its own task, so that closing or cancelling this generator cancels
    the pending LLM or tool call with plain asyncio cancellation and waits for the turn's DB
    session to close. A client disconnect cancels the stream through an anyio cancel scope,
    which LangGraph's stream does not survive: it would leave the running node orphaned."""
    events: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
    task = asyncio.create_task(
        _turn(
            events.put_nowait,
            llm,
            meter,
            sessionmaker,
            embedder,
            cv_id,
            message,
            history,
            profile_summary,
            edits,
        )
    )
    task.add_done_callback(lambda _: events.put_nowait(None))
    try:
        while (event := await events.get()) is not None:
            yield event
        task.result()
    finally:
        task.cancel()
        with anyio.CancelScope(shield=True), contextlib.suppress(asyncio.CancelledError):
            await task


async def _turn(
    emit: Callable[[AgentEvent], None],
    llm: LLMClient,
    meter: UsageMeter,
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    cv_id: uuid.UUID | None,
    message: str,
    history: list[dict[str, Any]],
    profile_summary: str,
    edits: str,
) -> None:
    """One turn with its own DB session (an SSE stream outlives the request scope), traced as
    one `chat` span, logging one `chat_turn` summary line when it ends."""
    watch = Stopwatch()
    tool_calls = 0
    outcome = "incomplete"
    async with sessionmaker() as session:
        toolbox = Toolbox(session, embedder, cv_id)
        span = telemetry.start_chat(
            request_id=request_id_var.get(), has_cv=cv_id is not None, history_turns=len(history)
        )
        try:
            agent = run_agent(llm, toolbox, message, history, profile_summary, edits=edits)
            async for event in telemetry.within(span, agent):
                tool_calls += event.type == "tool_call"
                if event.type in ("answer", "error"):
                    outcome = event.type
                emit(event)
        finally:
            telemetry.end_chat(
                span, outcome=outcome, llm_calls=len(meter.calls), tool_calls=tool_calls
            )
            _log_turn(outcome, meter, tool_calls, watch.elapsed_s)


def _log_turn(outcome: str, meter: UsageMeter, tool_calls: int, elapsed_s: float) -> None:
    fields = {
        "outcome": outcome,
        "llm_calls": len(meter.calls),
        "tool_calls": tool_calls,
        "input_tokens": meter.input_tokens,
        "output_tokens": meter.output_tokens,
        "duration_ms": round(elapsed_s * 1000),
    }
    log.info(
        "chat_turn " + " ".join(f"{name}=%s" for name in fields),
        *fields.values(),
        extra={"event": "chat_turn", **fields},
    )


async def with_deadline(
    events: AsyncGenerator[AgentEvent], timeout_s: float
) -> AsyncGenerator[AgentEvent]:
    """Ends the turn with an error event once it has run `timeout_s`; closing the agent's
    generator cancels its pending LLM or tool call."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    try:
        while (event := await _next_before(events, deadline)) is not None:
            yield event
    except TimeoutError:
        log.warning("chat turn stopped after %.0fs", timeout_s)
        metrics.recorder.rejected("chat_timeout")
        yield error_event(TIMEOUT_MESSAGE)
    finally:
        await events.aclose()


async def _next_before(events: AsyncIterator[AgentEvent], deadline: float) -> AgentEvent | None:
    async with asyncio.timeout_at(deadline):
        return await anext(events, None)


class Gate(Protocol):
    async def count(self, client_id: str) -> Ticket: ...

    async def uncount(self, ticket: Ticket) -> None: ...

    async def admit(self, ticket: Ticket) -> None: ...


@dataclass(frozen=True, slots=True)
class ChatGuards:
    gate: Gate
    slots: StreamSlots
    duplicates: DuplicateGuard
    answers: AnswerCache | None
    timeout_s: float
    flights: Flights = field(default_factory=Flights)


async def start_turn(
    guards: ChatGuards,
    client_id: str,
    turn: Turn,
    run: Callable[[], AsyncGenerator[AgentEvent]],
) -> AsyncIterator[AgentEvent]:
    """Admits a turn before its first event, so a refusal is an HTTP error and not an event.
    The request counts against the client's rate before anything is looked up. A cached first
    turn is then replayed, as is the answer of an identical one still running once it is there
    (either counts as a request, not as tokens); anything else takes a
    stream slot that it holds until the stream ends, must not repeat the client's last message
    and gets past the budget and the client's daily limit. A turn refused by any of those is
    neither counted nor remembered, and one that ends without an answer (an error, a timeout,
    a client that went away) is forgotten, so its retry is not refused as a duplicate."""
    ticket = await guards.gate.count(client_id)
    key: bytes | None = None
    if guards.answers is not None and turn.cacheable:
        key, cached = await guards.answers.lookup(turn)
        if key is not None and cached is None:
            cached = await guards.flights.follow(key, client_id)
        if cached is not None:
            return replay(cached)
    flight = None if key is None else guards.flights.lead(key, client_id, guards.timeout_s)
    fingerprint = turn.fingerprint()
    try:
        slot = await _reserve(guards, ticket, fingerprint)
    except BaseException as exc:
        if flight is not None:
            guards.flights.land(flight, None)
        if isinstance(exc, Exception):
            await guards.gate.uncount(ticket)
        raise
    events: AsyncGenerator[AgentEvent] = _forgetting_unanswered(
        with_deadline(run(), guards.timeout_s),
        lambda: guards.duplicates.forget(client_id, fingerprint),
    )
    if guards.answers is not None and key is not None:
        events = recording(guards.answers, key, turn, events)
    if flight is not None:
        events = landing(guards.flights, flight, events)
    return _holding(slot, events)


async def _reserve(guards: ChatGuards, ticket: Ticket, fingerprint: str) -> Slot:
    """The stream slot of a turn that passed every check; a refused one keeps nothing."""
    slot = guards.slots.acquire(ticket.client_id)
    try:
        guards.duplicates.check(ticket.client_id, fingerprint)
    except BaseException:
        slot.release()
        raise
    try:
        await guards.gate.admit(ticket)
    except BaseException:
        guards.duplicates.forget(ticket.client_id, fingerprint)
        slot.release()
        raise
    return slot


async def _forgetting_unanswered(
    events: AsyncGenerator[AgentEvent], forget: Callable[[], None]
) -> AsyncGenerator[AgentEvent]:
    answered = False
    try:
        async for event in events:
            answered = answered or event.type == "answer"
            yield event
    finally:
        if not answered:
            forget()
        await events.aclose()


async def _holding(slot: Slot, events: AsyncGenerator[AgentEvent]) -> AsyncGenerator[AgentEvent]:
    """Closes the inner generators when the client goes away, instead of leaving them (and the
    pending LLM call) to the garbage collector."""
    try:
        async for event in events:
            yield event
    finally:
        slot.release()
        await events.aclose()
