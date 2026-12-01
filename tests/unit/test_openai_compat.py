import json
from typing import Any

import httpx
import pytest

from jobmatcher.errors import ExtractionError, LLMError
from jobmatcher.llm import (
    OpenAICompatClient,
    complete_validated,
    from_openai_message,
    to_openai_messages,
)

ASK: dict[str, Any] = {
    "system": "s",
    "user": "u",
    "schema": {},
    "max_tokens": 8,
    "parse": json.loads,
}


def test_messages_round_trip_tool_calls_and_results() -> None:
    messages = [
        {"role": "user", "content": "remote python?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Searching."},
                {"type": "tool_use", "id": "t1", "name": "search_jobs", "input": {"query": "py"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "[]", "is_error": False}
            ],
        },
    ]
    assert to_openai_messages(messages) == [
        {"role": "user", "content": "remote python?"},
        {
            "role": "assistant",
            "content": "Searching.",
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "search_jobs", "arguments": '{"query": "py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "[]"},
    ]


def test_response_is_converted_to_content_blocks() -> None:
    response = from_openai_message(
        {
            "content": None,
            "tool_calls": [
                {"function": {"name": "get_job", "arguments": '{"job_id": 3}'}},
                {"id": "x", "function": {"name": "get_job", "arguments": "not json"}},
            ],
        }
    )
    assert response == {
        "content": [
            {"type": "tool_use", "id": "call_0", "name": "get_job", "input": {"job_id": 3}},
            {"type": "tool_use", "id": "x", "name": "get_job", "input": {}},
        ]
    }


@pytest.mark.asyncio
async def test_create_message_sends_tools_and_choice() -> None:
    sent: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    client = OpenAICompatClient("http://ollama/v1", "qwen2.5:7b")
    client._http = httpx.AsyncClient(
        base_url="http://ollama/v1", transport=httpx.MockTransport(handler)
    )
    result = await client.create_message(
        system="sys",
        messages=[{"role": "user", "content": "q"}],
        tools=[{"name": "search_jobs", "description": "d", "input_schema": {"type": "object"}}],
        tool_choice={"type": "auto"},
    )

    assert result == {"content": [{"type": "text", "text": "hi"}], "stop_reason": None}
    assert sent["model"] == "qwen2.5:7b"
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert sent["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert sent["tool_choice"] == "auto"

    sent.clear()
    await client.create_message(
        system="sys",
        messages=[{"role": "user", "content": "q"}],
        tools=[{"name": "search_jobs", "description": "d", "input_schema": {}}],
        tool_choice={"type": "none"},
    )
    assert "tools" not in sent and "tool_choice" not in sent


def test_chat_overrides_only_the_chat_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from jobmatcher import llm as llm_module
    from jobmatcher.config import Settings

    settings = Settings(
        llm_base_url="http://ollama:11434/v1",
        llm_model="qwen2.5:7b",
        chat_llm_base_url="https://api.groq.com/openai/v1",
        chat_llm_model="llama-3.3-70b-versatile",
        chat_llm_api_key="gsk_test",
    )
    monkeypatch.setattr(llm_module, "get_settings", lambda: settings)

    extraction = llm_module.get_llm("extraction")
    chat = llm_module.get_llm("chat")
    assert isinstance(extraction, OpenAICompatClient) and isinstance(chat, OpenAICompatClient)
    assert (extraction.model, str(extraction._http.base_url)) == (
        "qwen2.5:7b",
        "http://ollama:11434/v1/",
    )
    assert chat.model == "llama-3.3-70b-versatile"
    assert chat._http.headers["Authorization"] == "Bearer gsk_test"


def test_chat_on_another_provider_inherits_no_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobmatcher import llm as llm_module
    from jobmatcher.config import Settings

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="anthropic",
        llm_api_key="sk-ant-secret",
        llm_model="claude-haiku-5-5",
        chat_llm_provider="openai_compat",
        chat_llm_base_url="https://api.groq.com/openai/v1",
        chat_llm_model="openai/gpt-oss-120b",
    )
    monkeypatch.setattr(llm_module, "get_settings", lambda: settings)

    chat = llm_module.get_llm("chat")
    assert isinstance(chat, OpenAICompatClient)
    assert chat.model == "openai/gpt-oss-120b"
    assert "Authorization" not in chat._http.headers


def test_chat_on_another_host_does_not_get_the_base_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from jobmatcher import llm as llm_module
    from jobmatcher.config import Settings

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_base_url="https://api.groq.com/openai/v1",
        llm_api_key="gsk_secret",
        chat_llm_base_url="http://ollama:11434/v1",
    )
    monkeypatch.setattr(llm_module, "get_settings", lambda: settings)

    chat = llm_module.get_llm("chat")
    assert isinstance(chat, OpenAICompatClient)
    assert chat.base_url == "http://ollama:11434/v1"
    assert "Authorization" not in chat._http.headers


@pytest.mark.asyncio
async def test_rate_limit_and_tool_use_failed_are_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from jobmatcher import llm as llm_module

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(llm_module.asyncio, "sleep", no_sleep)
    responses = [
        httpx.Response(429, headers={"retry-after": "2"}, json={"error": "rate"}),
        httpx.Response(400, json={"error": {"code": "tool_use_failed"}}),
        httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
    ]
    client = OpenAICompatClient("http://groq/v1", "m")
    client._http = httpx.AsyncClient(
        base_url="http://groq/v1", transport=httpx.MockTransport(lambda _: responses.pop(0))
    )
    assert await client.complete_json(system="s", user="u", schema={}) == "ok"
    assert responses == []


@pytest.mark.asyncio
async def test_rate_limit_hinting_minutes_fails_without_waiting() -> None:
    sent: list[httpx.Request] = []
    body = {"error": {"message": "Rate limit reached. Please try again in 7m12.48s."}}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(429, json=body)

    with pytest.raises(LLMError):
        await _client(handler).complete_json(system="s", user="u", schema={})
    assert len(sent) == 1


def test_retry_delay_reads_body_hint() -> None:
    from jobmatcher.llm import _retry_delay

    body = {"error": {"message": "Rate limit reached. Please try again in 19.79s. Upgrade"}}
    assert _retry_delay(httpx.Response(429, json=body)) == 19.79
    assert _retry_delay(httpx.Response(429, headers={"retry-after": "3"})) == 3.0
    assert _retry_delay(httpx.Response(429, json={})) == 10.0


@pytest.mark.parametrize(
    ("hint", "seconds"), [("7m12.48s", 432.48), ("590ms", 0.59), ("1h2m3s", 3723.0)]
)
def test_retry_delay_reads_minutes_and_milliseconds_in_the_body_hint(
    hint: str, seconds: float
) -> None:
    from jobmatcher.llm import _retry_delay

    body = {"error": {"message": f"Rate limit reached. Please try again in {hint}. Upgrade"}}
    assert _retry_delay(httpx.Response(429, json=body)) == pytest.approx(seconds)


def test_retry_delay_accepts_http_date_and_ignores_garbage() -> None:
    from datetime import UTC, datetime, timedelta
    from email.utils import format_datetime

    from jobmatcher.llm import _retry_delay

    soon = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    assert 25 < _retry_delay(httpx.Response(429, headers={"retry-after": soon})) <= 30
    past = "Wed, 21 Oct 2015 07:28:00 GMT"
    assert _retry_delay(httpx.Response(429, headers={"retry-after": past})) == 0.0
    body = {"error": {"message": "try again in 4.5s"}}
    garbage = httpx.Response(429, headers={"retry-after": "soon"}, json=body)
    assert _retry_delay(garbage) == 4.5


def _client(handler: Any, **kwargs: Any) -> OpenAICompatClient:
    http = httpx.AsyncClient(base_url="http://ollama/v1", transport=httpx.MockTransport(handler))
    return OpenAICompatClient("http://ollama/v1", "qwen2.5:7b", http=http, **kwargs)


@pytest.mark.asyncio
async def test_complete_json_sends_schema_as_response_format() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    schema = {"type": "object"}
    await _client(handler).complete_json(system="s", user="u", schema=schema)
    await _client(handler, structured_output=False).complete_json(
        system="s", user="u", schema=schema
    )

    assert sent[0]["response_format"]["json_schema"]["schema"] == schema
    assert "response_format" not in sent[1]


@pytest.mark.asyncio
async def test_only_complete_json_is_sent_with_temperature_zero() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = _client(handler)
    await client.complete_json(system="s", user="u", schema={"type": "object"})
    await client.create_message(system="s", messages=[{"role": "user", "content": "q"}], tools=[])

    assert [body.get("temperature") for body in sent] == [0, None]


@pytest.mark.asyncio
async def test_usage_is_metered_and_recorded() -> None:
    from jobmatcher.budget.pricing import TokenUsage
    from jobmatcher.observability import UsageMeter

    records: list[dict[str, Any]] = []

    class Ledger:
        async def record(self, **entry: Any) -> float:
            records.append(entry)
            return 0.0

    body = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30},
    }
    meter = UsageMeter()
    client = _client(
        lambda _: httpx.Response(200, json=body),
        ledger=Ledger(),
        meter=meter,
        purpose="chat",
        client_id="c1",
    )
    await client.complete_json(system="s", user="u", schema={})

    assert (meter.input_tokens, meter.output_tokens) == (120, 30)
    assert meter.calls[0].ok and meter.calls[0].purpose == "chat"
    assert records == [
        {
            "purpose": "chat",
            "model": "qwen2.5:7b",
            "usage": TokenUsage(120, 30),
            "client_id": "c1",
            "estimated": False,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, text="not json"),
    ],
)
async def test_provider_failures_become_llm_error(response: httpx.Response) -> None:
    from jobmatcher.errors import LLMError
    from jobmatcher.observability import UsageMeter

    meter = UsageMeter()
    with pytest.raises(LLMError):
        await _client(lambda _: response, meter=meter).complete_json(
            system="s", user="u", schema={}
        )
    assert [c.ok for c in meter.calls] == [False]


@pytest.mark.asyncio
async def test_network_error_becomes_llm_error() -> None:
    from jobmatcher.errors import LLMError

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError):
        await _client(handler).complete_json(system="s", user="u", schema={})


@pytest.mark.asyncio
async def test_reasoning_effort_is_sent_only_when_set() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    await _client(handler, reasoning_effort="low").complete_json(system="s", user="u", schema={})
    await _client(handler).complete_json(system="s", user="u", schema={})
    assert sent[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in sent[1]


@pytest.mark.parametrize(
    ("base_url", "model", "refused"),
    [
        ("https://api.groq.com/openai/v1", "hosted-unpriced-model", True),
        ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", False),
        ("http://ollama:11434/v1", "local-unpriced-model", False),
    ],
)
def test_a_hosted_model_without_a_price_stops_startup(
    base_url: str, model: str, refused: bool
) -> None:
    from jobmatcher.config import Settings
    from jobmatcher.errors import ModelUnpriced
    from jobmatcher.llm import require_priced_models

    settings = Settings(_env_file=None, llm_base_url=base_url, llm_model=model)  # type: ignore[call-arg]
    if not refused:
        require_priced_models(settings)
        return
    with pytest.raises(ModelUnpriced, match=model):
        require_priced_models(settings)


@pytest.mark.asyncio
async def test_error_message_keeps_the_code_but_not_the_generated_text() -> None:
    from jobmatcher.errors import LLMError

    body = {
        "error": {
            "message": "Failed to call a function",
            "type": "invalid_request_error",
            "code": "tool_use_failed",
            "failed_generation": "the candidate's CV says",
        }
    }
    client = _client(lambda _: httpx.Response(400, json=body))
    with pytest.raises(LLMError) as raised:
        await client.complete_json(system="s", user="u", schema={})
    assert str(raised.value) == "400 from LLM (tool_use_failed)"
    assert raised.value.status_code == 400


@pytest.mark.parametrize(
    "message",
    [
        {"tool_calls": [{"function": {"arguments": "{}"}}]},
        {"tool_calls": [{"name": "get_job"}]},
        {"tool_calls": ["get_job"]},
    ],
)
def test_malformed_tool_call_is_an_llm_error(message: dict[str, object]) -> None:
    with pytest.raises(LLMError, match="malformed"):
        from_openai_message(message)


@pytest.mark.parametrize(
    ("choice", "stop_reason"),
    [
        ({"finish_reason": "stop", "message": {"content": "{}"}}, "stop"),
        ({"finish_reason": "length", "message": {"content": "{"}}, "max_tokens"),
        ({"finish_reason": "content_filter", "message": {"content": ""}}, "refusal"),
        ({"finish_reason": "stop", "message": {"refusal": "I cannot"}}, "refusal"),
    ],
)
async def test_the_finish_reason_becomes_a_stop_reason(
    choice: dict[str, Any], stop_reason: str
) -> None:
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"choices": [choice]})

    transport = httpx.MockTransport(handle)
    async with httpx.AsyncClient(transport=transport, base_url="http://llm") as http:
        llm = OpenAICompatClient("http://llm", "m", http=http)
        reply = await llm.create_message(system="s", messages=[], tools=[])
        assert reply["stop_reason"] == stop_reason
        calls.clear()
        if stop_reason == "stop":
            assert await complete_validated(llm, **ASK) == {}
        else:
            with pytest.raises(ExtractionError, match=stop_reason):
                await complete_validated(llm, **ASK)
    assert len(calls) == 1
