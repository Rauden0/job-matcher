import json
import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest
from fakes import RecordingLedger, ScriptedModel, ScriptedSdk
from prometheus_client import REGISTRY

from jobmatcher import llm as llm_module
from jobmatcher.budget.pricing import TokenUsage, cost_usd
from jobmatcher.errors import LLMError
from jobmatcher.llm import AnthropicClient, OpenAICompatClient

GROQ = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-120b"
ANSWER = {
    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 30},
}


def tool_use_failed(**error: Any) -> httpx.Response:
    body = {
        "error": {
            "message": "Failed to call a function. See 'failed_generation' for more details.",
            "type": "invalid_request_error",
            "code": "tool_use_failed",
            **error,
        }
    }
    return httpx.Response(400, json=body)


class Groq:
    """Answers each request with the next scripted response and keeps the request bodies."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.sent: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(json.loads(request.content))
        return self.responses.pop(0)


def groq_client(
    groq: Callable[[httpx.Request], httpx.Response], ledger: RecordingLedger, **kwargs: Any
) -> OpenAICompatClient:
    return OpenAICompatClient(
        GROQ,
        MODEL,
        purpose="chat",
        client_id="client-1",
        ledger=ledger,  # type: ignore[arg-type]
        http=httpx.AsyncClient(base_url=GROQ, transport=httpx.MockTransport(groq)),
        **kwargs,
    )


def prompt_tokens(request: dict[str, Any], chars_per_token: float) -> int:
    return math.ceil(len(json.dumps(request, ensure_ascii=False)) / chars_per_token)


async def test_tool_use_failed_then_success_writes_an_estimated_row_and_the_answer() -> None:
    groq = Groq(tool_use_failed(failed_generation="g" * 300), httpx.Response(200, json=ANSWER))
    ledger = RecordingLedger()
    llm = groq_client(groq, ledger, estimate_chars_per_token=2.0)

    await llm.create_message(system="s", messages=[{"role": "user", "content": "q"}], tools=[])

    rejected, answered = ledger.records
    assert rejected == {
        "purpose": "chat",
        "model": MODEL,
        "usage": TokenUsage(prompt_tokens(groq.sent[0], 2.0), 150),
        "client_id": "client-1",
        "estimated": True,
    }
    assert (answered["usage"], answered["estimated"]) == (TokenUsage(120, 30), False)


@pytest.mark.parametrize(
    "response",
    [
        tool_use_failed(),
        tool_use_failed(failed_generation=None),
        httpx.Response(400, text="tool_use_failed"),
    ],
)
async def test_a_rejection_without_the_generation_is_charged_only_its_prompt(
    response: httpx.Response,
) -> None:
    groq = Groq(response, httpx.Response(200, json=ANSWER))
    ledger = RecordingLedger()
    llm = groq_client(groq, ledger)

    await llm.create_message(system="s", messages=[{"role": "user", "content": "q"}], tools=[])

    rejected, _ = ledger.records
    assert rejected["estimated"] is True
    assert rejected["usage"] == TokenUsage(
        prompt_tokens(groq.sent[0], llm.estimate_chars_per_token), 0
    )


async def test_tool_use_failed_on_the_last_attempt_is_charged_too() -> None:
    groq = Groq(tool_use_failed(failed_generation="g"))
    ledger = RecordingLedger()
    llm = groq_client(groq, ledger, attempts=1)

    with pytest.raises(LLMError, match="tool_use_failed"):
        await llm.complete_json(system="s", user="u", schema={})

    (rejected,) = ledger.records
    assert rejected["estimated"] is True
    assert rejected["usage"].output_tokens == 1


async def test_a_rate_limited_attempt_writes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(llm_module.asyncio, "sleep", no_sleep)
    rate_limited = httpx.Response(429, headers={"retry-after": "2"}, json={"error": "rate"})
    ledger = RecordingLedger()
    llm = groq_client(Groq(rate_limited, httpx.Response(200, json=ANSWER)), ledger)

    await llm.complete_json(system="s", user="u", schema={})

    assert [(r["usage"], r["estimated"]) for r in ledger.records] == [(TokenUsage(120, 30), False)]


def cost_metric() -> float:
    labels = {"purpose": "chat", "model": MODEL}
    return REGISTRY.get_sample_value("jobmatcher_llm_cost_usd_total", labels) or 0.0


async def test_the_cost_metric_counts_the_rejected_attempt() -> None:
    groq = Groq(tool_use_failed(failed_generation="g" * 300), httpx.Response(200, json=ANSWER))
    ledger = RecordingLedger()
    before = cost_metric()

    await groq_client(groq, ledger).complete_json(system="s", user="u", schema={})

    charged = sum(cost_usd(MODEL, record["usage"]) for record in ledger.records)
    assert cost_usd(MODEL, ledger.records[0]["usage"]) > 0
    assert cost_metric() == pytest.approx(before + charged)


async def test_the_anthropic_client_records_only_the_reported_usage() -> None:
    ledger = RecordingLedger()
    sdk = ScriptedSdk(ScriptedModel([{"type": "text", "text": "ok"}]))
    llm = AnthropicClient("key", "claude-haiku-5-5", ledger=ledger, sdk=sdk)  # type: ignore[arg-type]

    await llm.create_message(system="s", messages=[], tools=[])

    assert [(r["usage"], r["estimated"]) for r in ledger.records] == [
        (TokenUsage(100, 20, 900, 50), False)
    ]


async def test_an_anthropic_bad_request_writes_nothing() -> None:
    body = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "tool_use_failed"},
    }

    class Rejecting:
        async def create(self, **_: Any) -> None:
            request = httpx.Request("POST", "http://x")
            raise anthropic.BadRequestError(
                "tool_use_failed", response=httpx.Response(400, request=request), body=body
            )

    ledger = RecordingLedger()
    llm = AnthropicClient(
        "key",
        "claude-haiku-5-5",
        ledger=ledger,  # type: ignore[arg-type]
        sdk=SimpleNamespace(messages=Rejecting()),
    )

    with pytest.raises(LLMError):
        await llm.complete_json(system="s", user="u", schema={})

    assert ledger.records == []
