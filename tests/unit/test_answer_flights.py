import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from jobmatcher.agent import session as chat_session
from jobmatcher.agent.answers import PostgresAnswerCache, Turn, answer_key
from jobmatcher.agent.loop import AgentEvent
from jobmatcher.budget.limits import DuplicateGuard, StreamSlots, Ticket
from jobmatcher.db import cache_store
from jobmatcher.errors import RateLimited

TURN = Turn("python v Brně", None, "session:a", "", model="m")
ANSWER = AgentEvent("answer", {"text": "Heureka.", "unverified_urls": []})


class Gate:
    async def count(self, client_id: str) -> Ticket:
        return Ticket("chat", client_id, datetime.now(UTC))

    async def uncount(self, ticket: Ticket) -> None:
        return None

    async def admit(self, ticket: Ticket) -> None:
        return None


class EmptyAnswers:
    async def lookup(self, turn: Turn) -> tuple[bytes | None, list[AgentEvent] | None]:
        return answer_key(turn), None

    async def store(self, key: bytes, turn: Turn, events: list[AgentEvent]) -> None:
        return None


class Agent:
    """Counts the turns it runs; each waits for `go`, then ends with `last`."""

    def __init__(self, last: AgentEvent = ANSWER) -> None:
        self.runs = 0
        self.go = asyncio.Event()
        self.last = last

    async def run(self) -> AsyncGenerator[AgentEvent]:
        self.runs += 1
        await self.go.wait()
        yield self.last


def guards(timeout_s: float = 60) -> chat_session.ChatGuards:
    slots = StreamSlots(total=4, per_client=2, hold_s=60)
    return chat_session.ChatGuards(Gate(), slots, DuplicateGuard(10), EmptyAnswers(), timeout_s)


async def turn(shared: chat_session.ChatGuards, client_id: str, agent: Agent) -> list[AgentEvent]:
    events = await chat_session.start_turn(shared, client_id, TURN, agent.run)
    return [event async for event in events]


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def test_identical_first_turns_run_the_agent_once() -> None:
    shared, agent = guards(), Agent()
    turns = [asyncio.create_task(turn(shared, c, agent)) for c in ("a", "b", "c")]
    await settle()
    agent.go.set()

    leader, *followers = await asyncio.gather(*turns)

    assert agent.runs == 1
    assert leader == [ANSWER]
    assert [e.data["cached"] for events in followers for e in events] == [True, True]
    assert len(shared.flights) == 0


async def test_followers_of_a_failed_turn_run_their_own() -> None:
    shared, agent = guards(), Agent(AgentEvent("error", {"message": "down"}))
    turns = [asyncio.create_task(turn(shared, c, agent)) for c in ("a", "b")]
    await settle()
    agent.go.set()

    await asyncio.gather(*turns)

    assert agent.runs == 2
    assert len(shared.flights) == 0


async def test_the_same_client_sending_a_running_turn_again_is_a_duplicate() -> None:
    shared, agent = guards(), Agent()
    first = asyncio.create_task(turn(shared, "a", agent))
    await settle()

    with pytest.raises(RateLimited, match="just sent"):
        await turn(shared, "a", agent)

    agent.go.set()
    assert await first == [ANSWER]


async def test_a_turn_whose_stream_never_starts_is_not_waited_for_past_the_timeout() -> None:
    shared, agent = guards(timeout_s=0.05), Agent()
    await chat_session.start_turn(shared, "a", TURN, agent.run)  # never iterated
    agent.go.set()

    assert await turn(shared, "b", agent) == [ANSWER]
    assert agent.runs == 1


class Sessions:
    @asynccontextmanager
    async def begin(self) -> AsyncIterator[None]:
        yield None


@pytest.mark.parametrize(("facts_at_read", "stored"), [("old", False), ("new", True)])
async def test_answer_is_stored_only_if_its_jobs_are_as_the_tools_read_them(
    monkeypatch: pytest.MonkeyPatch, facts_at_read: str, stored: bool
) -> None:
    url = "https://jobs.example/1"
    saved: list[Any] = []

    async def cited_jobs(session: object, urls: list[str]) -> list[list[Any]]:
        return [[url, 1, "hash", "new"]]

    async def store_answer(*args: Any) -> None:
        saved.append(args)

    monkeypatch.setattr(cache_store, "cited_jobs", cited_jobs)
    monkeypatch.setattr(cache_store, "store_answer", store_answer)
    answers = PostgresAnswerCache(Sessions(), timedelta(minutes=10))  # type: ignore[arg-type]
    answer = AgentEvent(
        "answer",
        {"text": f"Zkus {url}", "unverified_urls": []},
        read_jobs={url: [[url, 1, "hash", facts_at_read]]},
    )

    await answers.store(b"k", TURN, [answer])

    assert bool(saved) is stored
