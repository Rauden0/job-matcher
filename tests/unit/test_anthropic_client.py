import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import RecordingLedger

from jobmatcher.budget.guard import BudgetGuard, BudgetPolicy
from jobmatcher.budget.pricing import TokenUsage
from jobmatcher.errors import BudgetExceeded, ExtractionError
from jobmatcher.llm import AnthropicClient, complete_validated, usage_of


def response(text: str = '{"sen": null}') -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(
            input_tokens=900,
            output_tokens=40,
            cache_read_input_tokens=300,
            cache_creation_input_tokens=None,
        ),
    )


@dataclass
class FakeMessages:
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def create(self, **params: Any) -> SimpleNamespace:
        self.calls.append(params)
        return response()


@dataclass
class FakeSdk:
    messages: FakeMessages = field(default_factory=FakeMessages)


def client(ledger: RecordingLedger, **kwargs: Any) -> tuple[AnthropicClient, FakeSdk]:
    sdk = FakeSdk()
    llm = AnthropicClient(
        "key",
        "claude-haiku-5-5",
        ledger=ledger,  # type: ignore[arg-type]
        guard=BudgetGuard(ledger, BudgetPolicy(40.0)),
        sdk=sdk,
        **kwargs,
    )
    return llm, sdk


def test_usage_of_reads_cache_tokens() -> None:
    assert usage_of(response()) == TokenUsage(900, 40, 300, 0)


async def test_complete_json_uses_structured_output_without_thinking() -> None:
    ledger = RecordingLedger()
    llm, sdk = client(ledger)
    text = await llm.complete_json(system="s", user="u", schema={"type": "object"})

    (call,) = sdk.messages.calls
    assert text == '{"sen": null}'
    assert call["model"] == "claude-haiku-5-5"
    assert call["thinking"] == {"type": "disabled"}
    assert call["output_config"]["effort"] == "low"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert ledger.records[0]["purpose"] == "extraction"


@pytest.mark.parametrize(
    ("model", "effort", "thinking"),
    [
        ("claude-haiku-5-5", "low", {"type": "disabled"}),
        ("claude-haiku-5-5", "medium", {"type": "disabled"}),
        ("claude-haiku-5-5", "high", {"type": "disabled"}),
        ("claude-haiku-5-5", "max", None),
        ("claude-sonnet-5-5", "low", None),
        ("claude-sonnet-5-5", "high", None),
        ("claude-opus-5-5", "low", None),
        ("claude-opus-5-5-20261101", "medium", None),
    ],
)
async def test_extraction_turns_thinking_off_only_where_the_model_accepts_it(
    model: str, effort: str, thinking: dict[str, str] | None
) -> None:
    sdk = FakeSdk()
    llm = AnthropicClient("key", model, effort=effort, sdk=sdk)

    await llm.complete_json(system="s", user="u", schema={"type": "object"})

    for call in sdk.messages.calls:
        assert call.get("thinking") == thinking
        assert call["output_config"]["effort"] == effort


def test_chat_and_extraction_clients_get_their_own_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobmatcher import llm as llm_module
    from jobmatcher.config import Settings

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="anthropic",
        llm_api_key="key",
        llm_model="claude-haiku-5-5",
        llm_effort="low",
        chat_llm_effort="max",
    )
    monkeypatch.setattr(llm_module, "get_settings", lambda: settings)

    extraction, chat = llm_module.get_llm("extraction"), llm_module.get_llm("chat")

    assert isinstance(extraction, AnthropicClient) and isinstance(chat, AnthropicClient)
    assert (extraction.effort, chat.effort) == ("low", "max")


def test_clients_share_one_sdk_with_the_configured_timeout_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobmatcher import llm as llm_module
    from jobmatcher.config import Settings

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="anthropic",
        llm_api_key="key-shared",
        llm_timeout_s=30,
        llm_max_retries=1,
    )
    monkeypatch.setattr(llm_module, "get_settings", lambda: settings)

    clients = [llm_module.get_llm(p, client_id=c) for p in ("chat", "extraction") for c in "ab"]

    sdks = {id(c._client) for c in clients if isinstance(c, AnthropicClient)}
    assert len(sdks) == 1
    sdk = clients[0]._client  # type: ignore[union-attr]
    assert (sdk.timeout.read, sdk.timeout.connect, sdk.max_retries) == (30, 5, 1)


async def test_chat_caches_tools_and_system_and_records_client() -> None:
    ledger = RecordingLedger()
    llm, sdk = client(ledger, purpose="chat", client_id="abc")
    tools = [{"name": "a"}, {"name": "b"}]
    await llm.create_message(system="s", messages=[], tools=tools)

    (call,) = sdk.messages.calls
    assert "cache_control" not in call["tools"][0]
    assert call["tools"][1]["cache_control"] == {"type": "ephemeral"}
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert call["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in tools[1]
    assert ledger.records[0]["client_id"] == "abc"


async def test_exhausted_budget_blocks_the_call() -> None:
    ledger = RecordingLedger(spent=41.0)
    llm, sdk = client(ledger)
    with pytest.raises(BudgetExceeded):
        await llm.complete_json(system="s", user="u", schema={})
    assert not sdk.messages.calls


async def test_sdk_errors_become_llm_error() -> None:
    import anthropic
    import httpx

    from jobmatcher.errors import LLMError

    class FailingMessages:
        async def create(self, **_: Any) -> None:
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "http://x"))

    llm = AnthropicClient(
        "key", "claude-haiku-5-5", sdk=SimpleNamespace(messages=FailingMessages())
    )
    with pytest.raises(LLMError):
        await llm.complete_json(system="s", user="u", schema={})


@dataclass
class BrokenLedger(RecordingLedger):
    async def record(self, **entry: Any) -> float:
        from sqlalchemy.exc import OperationalError

        raise OperationalError("INSERT", {}, ConnectionRefusedError())


async def test_ledger_failure_keeps_the_paid_answer(caplog: pytest.LogCaptureFixture) -> None:
    llm, _ = client(BrokenLedger())
    assert await llm.complete_json(system="s", user="u", schema={}) == '{"sen": null}'
    assert "llm_usage_write_failed" in [getattr(r, "event", None) for r in caplog.records]


async def test_sdk_error_message_leaves_out_the_body() -> None:
    import anthropic
    import httpx

    from jobmatcher.errors import LLMError

    body = {"type": "error", "error": {"type": "invalid_request_error", "message": "CV text"}}

    class FailingMessages:
        async def create(self, **_: Any) -> None:
            request = httpx.Request("POST", "http://x")
            raise anthropic.BadRequestError(
                "CV text", response=httpx.Response(400, request=request), body=body
            )

    llm = AnthropicClient(
        "key", "claude-haiku-5-5", sdk=SimpleNamespace(messages=FailingMessages())
    )
    with pytest.raises(LLMError) as raised:
        await llm.complete_json(system="s", user="u", schema={})
    assert str(raised.value) == "anthropic: BadRequestError 400 (invalid_request_error)"


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
async def test_a_refused_or_cut_off_json_reply_is_not_asked_for_again(stop_reason: str) -> None:
    class Stopped(FakeMessages):
        async def create(self, **params: Any) -> SimpleNamespace:
            reply = await super().create(**params)
            reply.stop_reason = stop_reason
            return reply

    ledger = RecordingLedger()
    llm, sdk = client(ledger)
    sdk.messages = llm._client.messages = Stopped()
    with pytest.raises(ExtractionError, match=stop_reason):
        await complete_validated(
            llm, system="s", user="u", schema={}, max_tokens=8, parse=json.loads
        )
    assert len(sdk.messages.calls) == len(ledger.records) == 1
