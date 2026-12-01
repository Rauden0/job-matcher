import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher import metrics
from jobmatcher.agent.citations import cited_urls
from jobmatcher.agent.loop import SYSTEM, AgentEvent
from jobmatcher.agent.tools import Toolbox
from jobmatcher.caching import normalize_text
from jobmatcher.config import get_settings
from jobmatcher.db import cache_store
from jobmatcher.logs import get_logger

log = get_logger(__name__)


def _code_version() -> str:
    """Changes with any deploy that changes the package's code, so no answer outlives the code
    that produced it: the prompt, tools and ranking, but also the provider client, the
    sanitising of tool results and the skill names. Falls back to the package version where
    the sources are not shipped."""
    try:
        digest = hashlib.sha256(version("jobmatcher").encode())
    except PackageNotFoundError:
        digest = hashlib.sha256()
    root = Path(__file__).resolve().parent.parent
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


ANSWER_VERSION = hashlib.sha256(
    json.dumps(
        [_code_version(), SYSTEM, Toolbox.definitions()],
        sort_keys=True,
    ).encode()
).hexdigest()


@dataclass(frozen=True, slots=True)
class Turn:
    message: str
    cv_id: uuid.UUID | None
    owner_id: str
    profile_summary: str
    history: list[dict[str, Any]] = field(default_factory=list)
    # The provider client, model and effort, and the embedding model that ranks the search;
    # None when unknown, which disables the cache.
    model: str | None = None
    # What the user edited in their profile (`cv.profile.edits_summary`); empty without edits.
    edits: str = ""

    def fingerprint(self) -> str:
        material = [
            normalize_text(self.message).casefold(),
            str(self.cv_id),
            self.history,
            self.edits,
        ]
        return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()

    @property
    def cacheable(self) -> bool:
        return not self.history and self.model is not None

    @property
    def personal(self) -> bool:
        """Whether the answer depends on the user: a CV, or edits of their profile."""
        return self.cv_id is not None or bool(self.edits)


def answer_key(turn: Turn) -> bytes:
    """A personal answer (a CV or profile edits) is scoped to its owner and to the CV, so it
    never reaches anyone else; any other answer depends on nothing personal and is shared. The
    index version is not part of it, since some job changes every few minutes: a hit is
    checked against the jobs it cites instead (`PostgresAnswerCache.lookup`)."""
    s = get_settings()
    material = [
        ANSWER_VERSION,
        s.agent_max_rounds,
        s.agent_max_calls_per_round,
        s.agent_compact_chars,
        turn.model,
        normalize_text(turn.message).casefold(),
        str(turn.cv_id) if turn.cv_id else None,
        turn.owner_id if turn.personal else None,
        hashlib.sha256(json.dumps([turn.profile_summary, turn.edits]).encode()).hexdigest(),
    ]
    return hashlib.sha256(json.dumps(material).encode()).digest()


def cacheable_events(events: list[AgentEvent]) -> bool:
    """Only a finished turn whose answer cites nothing the tools did not return."""
    if not events or events[-1].type != "answer":
        return False
    answer = events[-1].data
    return bool(answer.get("text")) and not answer.get("unverified_urls")


class AnswerCache(Protocol):
    async def lookup(self, turn: Turn) -> tuple[bytes | None, list[AgentEvent] | None]: ...

    async def store(self, key: bytes, turn: Turn, events: list[AgentEvent]) -> None: ...


class PostgresAnswerCache:
    """Rows in `chat_answer_cache`, shared by replicas and surviving restarts. A row keeps the
    cited jobs' ids and content hashes, and is served only while every one of them is still
    open, canonical and unchanged; otherwise it is deleted. Deleting a CV deletes its answers
    (foreign key), and the retention job deletes expired rows."""

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        ttl: timedelta,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.sessionmaker = sessionmaker
        self.ttl = ttl
        self.now = now

    async def lookup(self, turn: Turn) -> tuple[bytes | None, list[AgentEvent] | None]:
        """The turn's key and its cached events; no key when the cache cannot be read, so the
        turn runs uncached instead of failing."""
        key = answer_key(turn)
        try:
            async with self.sessionmaker.begin() as session:
                entry = await cache_store.cached_answer(session, key, self.now())
                stale = entry is not None and not await _still_cited(session, entry)
                if stale:
                    await cache_store.delete_answer(session, key)
        except (SQLAlchemyError, OSError) as exc:
            log.warning("chat answer cache unavailable: %s", exc)
            return None, None
        metrics.recorder.cache_lookup("chat_answer", entry is not None and not stale, stale=stale)
        if entry is None or stale:
            return key, None
        return key, [AgentEvent(row["type"], row["data"]) for row in entry["events"]]

    async def store(self, key: bytes, turn: Turn, events: list[AgentEvent]) -> None:
        rows = [{"type": e.type, "data": e.data} for e in events]
        urls = cited_urls(events[-1].data.get("text", ""))
        try:
            async with self.sessionmaker.begin() as session:
                jobs = await cache_store.cited_jobs(session, urls)
                if {job[0] for job in jobs} != set(urls):
                    return  # a cited job closed while the turn ran
                if _changed_since_read(jobs, events[-1].read_jobs):
                    return  # the answer was written from an older version of a cited job
                entry = {"events": rows, "jobs": jobs}
                await cache_store.store_answer(
                    session, key, turn.cv_id, entry, self.now() + self.ttl
                )
        except (SQLAlchemyError, OSError) as exc:
            log.warning("chat answer not cached: %s", exc)


def _changed_since_read(jobs: list[list[Any]], read: Mapping[str, list[list[Any]]]) -> bool:
    """Whether the jobs at a cited URL differ from what a tool first read there."""
    current: dict[str, list[list[Any]]] = {}
    for job in jobs:
        current.setdefault(job[0], []).append(job)
    return any(read.get(url, rows) != rows for url, rows in current.items())


async def _still_cited(session: AsyncSession, entry: dict[str, Any]) -> bool:
    jobs = entry.get("jobs")
    if not isinstance(jobs, list) or not isinstance(entry.get("events"), list):
        return False
    urls = sorted({job[0] for job in jobs})
    return await cache_store.cited_jobs(session, urls) == jobs


async def replay(events: list[AgentEvent]) -> AsyncIterator[AgentEvent]:
    for event in events:
        yield AgentEvent(event.type, {**event.data, "cached": True})


@dataclass(frozen=True, slots=True)
class Flight:
    """A first turn being answered, which identical ones wait for."""

    key: bytes
    client_id: str
    # Event loop time after which nobody waits for it: a stream that never started.
    deadline: float
    result: asyncio.Future[list[AgentEvent] | None]


class Flights:
    """The first turns this process is answering, by answer key, so that identical ones sent
    meanwhile wait for the leader's answer instead of paying for their own."""

    def __init__(self) -> None:
        self._leading: dict[bytes, Flight] = {}

    def __len__(self) -> int:
        return len(self._leading)

    def lead(self, key: bytes, client_id: str, timeout_s: float) -> Flight | None:
        """Registers a turn for identical ones to wait for; None when one already is."""
        loop = asyncio.get_running_loop()
        current = self._leading.get(key)
        if current is not None and loop.time() < current.deadline:
            return None
        flight = Flight(key, client_id, loop.time() + timeout_s, loop.create_future())
        self._leading[key] = flight
        return flight

    async def follow(self, key: bytes, client_id: str) -> list[AgentEvent] | None:
        """The events of the identical turn already running, once it ends; None when there is
        none to wait for or it ends without a cacheable answer. A client does not follow its
        own turn: sending it again is a duplicate, which is refused."""
        flight = self._leading.get(key)
        if flight is None or flight.client_id == client_id:
            return None
        try:
            async with asyncio.timeout_at(flight.deadline):
                return await asyncio.shield(flight.result)
        except TimeoutError:
            self.land(flight, None)
            return None

    def land(self, flight: Flight, events: list[AgentEvent] | None) -> None:
        if self._leading.get(flight.key) is flight:
            del self._leading[flight.key]
        if not flight.result.done():
            flight.result.set_result(events)


async def landing(
    flights: Flights, flight: Flight, events: AsyncGenerator[AgentEvent]
) -> AsyncGenerator[AgentEvent]:
    """Hands the leader's events to its followers when its stream ends, however it ends."""
    seen: list[AgentEvent] = []
    try:
        async for event in events:
            seen.append(event)
            yield event
    finally:
        flights.land(flight, seen if cacheable_events(seen) else None)
        await events.aclose()


async def recording(
    cache: AnswerCache, key: bytes, turn: Turn, events: AsyncGenerator[AgentEvent]
) -> AsyncGenerator[AgentEvent]:
    seen: list[AgentEvent] = []
    try:
        async for event in events:
            seen.append(event)
            yield event
    finally:
        await events.aclose()
    if cacheable_events(seen):
        await cache.store(key, turn, seen)
