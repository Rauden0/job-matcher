import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import jwt
from anthropic.types import Message, StopReason, TextBlock, Usage
from anthropic.types.messages import MessageBatchIndividualResponse, MessageBatchSucceededResult
from cryptography.hazmat.primitives.asymmetric import rsa

from jobmatcher.agent.tools import CitedJob
from jobmatcher.budget.ledger import Spend
from jobmatcher.budget.limits import Ticket
from jobmatcher.db.models import Job
from jobmatcher.errors import ToolError


class ScriptedModel:
    """Returns predefined responses and records what it was sent."""

    caches_prompts = False

    def __init__(self, *responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create_message(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"content": self.responses.pop(0)}


class ModelLLM:
    model = "qwen2.5:7b"


def named_job(url: str) -> CitedJob:
    """The title and company the fakes give the job at `url`."""
    return {"url": url, "title": f"Job {url.rsplit('/', 1)[-1]}", "company": "Acme"}


class FakeToolbox:
    """Its searches return one job, https://jobs.example/1; `open_jobs` are the URLs the
    database finds open."""

    def __init__(self, open_jobs: set[str] | None = None) -> None:
        self.seen_urls: set[str] = set()
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.open_urls = open_jobs or set()
        self.url_checks: list[list[str]] = []
        self.read_jobs: dict[str, list[list[Any]]] = {}
        self.named_jobs: dict[str, CitedJob] = {}

    async def open_jobs(self, urls: list[str]) -> dict[str, CitedJob]:
        self.url_checks.append(urls)
        return {url: named_job(url) for url in urls if url in self.open_urls}

    @staticmethod
    def definitions() -> list[dict[str, Any]]:
        return [{"name": "search_jobs", "description": "", "input_schema": {}}]

    async def call(self, name: str, raw: dict[str, Any]) -> Any:
        self.calls.append((name, raw))
        if name == "get_job":
            raise ToolError("job 99 does not exist")
        self.seen_urls.add("https://jobs.example/1")
        self.named_jobs.setdefault("https://jobs.example/1", named_job("https://jobs.example/1"))
        return [{"job_id": 1, "url": "https://jobs.example/1"}]


def tool_use(id_: str, name: str, **input_: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


@dataclass
class RecordingLedger:
    spent: float = 0.0
    records: list[dict[str, Any]] = field(default_factory=list)

    async def record(self, **entry: Any) -> float:
        self.records.append(entry)
        return 0.0

    async def spend(self, month: object, day: object) -> Spend:
        return Spend({"extraction": self.spent}, {})

    async def average_cost(self, purpose: str, *, batch: bool, since: Any) -> None:
        return None


def sdk_message(
    *content: Any,
    stop_reason: StopReason,
    usage: Usage | None = None,
    message_id: str = "msg_1",
    model: str = "claude-haiku-5-5",
    stop_details: Any = None,
) -> Message:
    """An Anthropic SDK `Message`; content blocks may be SDK blocks or their dicts."""
    return Message.model_validate(
        {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": list(content),
            "stop_reason": stop_reason,
            "stop_details": stop_details,
            "usage": usage or Usage(input_tokens=1, output_tokens=1),
        }
    )


class ScriptedSdk:
    """The part of the Anthropic SDK that AnthropicClient uses, answering a ScriptedModel's
    blocks as SDK messages."""

    def __init__(self, model: ScriptedModel) -> None:
        self.messages = self
        self.model = model

    async def create(self, **params: Any) -> Message:
        reply = await self.model.create_message(**params)
        calls_tool = any(block["type"] == "tool_use" for block in reply["content"])
        return sdk_message(
            *reply["content"],
            stop_reason="tool_use" if calls_tool else "end_turn",
            usage=Usage(
                input_tokens=100,
                output_tokens=20,
                cache_read_input_tokens=900,
                cache_creation_input_tokens=50,
            ),
            message_id=f"msg_{len(self.model.calls)}",
            model="claude-haiku-5-5-20261001",
        )


class StallingSdk:
    """Never answers, as a slow provider does when the client goes away or the deadline passes."""

    def __init__(self) -> None:
        self.messages = self
        self.waiting = asyncio.Event()

    async def create(self, **_: object) -> None:
        self.waiting.set()
        await asyncio.Event().wait()


def succeeded(custom_id: str, text: str) -> MessageBatchIndividualResponse:
    """A batch result as the SDK returns it, with the model's answer `text`."""
    message = sdk_message(
        TextBlock(type="text", text=text),
        stop_reason="end_turn",
        usage=Usage(input_tokens=800, output_tokens=60),
    )
    return MessageBatchIndividualResponse(
        custom_id=custom_id, result=MessageBatchSucceededResult(type="succeeded", message=message)
    )


class BatchResults:
    """What `messages.batches.results` returns: an async iterator over the results."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items

    def __aiter__(self) -> "BatchResults":
        return self

    async def __anext__(self) -> Any:
        if not self.items:
            raise StopAsyncIteration
        return self.items.pop(0)


@asynccontextmanager
async def no_session() -> AsyncIterator[None]:
    yield None


class NoRows:
    def all(self) -> list[Any]:
        return []


class EmptySession:
    """A session whose queries find nothing; `get` finds the given jobs."""

    def __init__(self, jobs: dict[int, Job] | None = None) -> None:
        self.jobs = jobs or {}

    async def get(self, _: type, key: int) -> Job | None:
        return self.jobs.get(key)

    async def execute(self, *_: object) -> NoRows:
        return NoRows()

    async def close(self) -> None:
        pass


class AdmitAll:
    """A chat gate that admits every turn."""

    async def count(self, client_id: str) -> Ticket:
        return Ticket("chat", client_id, datetime.now(UTC))

    async def uncount(self, ticket: Ticket) -> None:
        return None

    async def admit(self, ticket: Ticket) -> None:
        return None


class Stop(Exception):
    pass


class Sleeps:
    """Records the delays a loop sleeps for, and stops it with `Stop` at the `limit`-th."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)
        if len(self.delays) >= self.limit:
            raise Stop


def jwks(*keys: rsa.RSAPrivateKey) -> dict[str, Any]:
    """A key set of the keys' public halves, with kids k0, k1, ..."""
    entries = []
    for n, key in enumerate(keys):
        entry = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
        entries.append({**entry, "kid": f"k{n}", "use": "sig", "alg": "RS256"})
    return {"keys": entries}


class FakeJwksClient(jwt.PyJWKClient):
    """PyJWKClient with its cache and kid lookup, but the key set served from memory."""

    def __init__(self, uri: str, data: dict[str, Any]) -> None:
        super().__init__(uri, cache_jwk_set=False)
        self.data = data
        self.uris = [uri]

    def fetch_data(self) -> Any:
        return self.data
