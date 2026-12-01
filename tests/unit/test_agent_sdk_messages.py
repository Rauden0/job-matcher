from typing import Any

import pytest
from anthropic.types import (
    Message,
    RedactedThinkingBlock,
    RefusalStopDetails,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
)
from fakes import FakeToolbox, RecordingLedger, named_job, sdk_message

from jobmatcher.agent import loop
from jobmatcher.agent.loop import AgentEvent, run_agent
from jobmatcher.budget.pricing import TokenUsage
from jobmatcher.llm import AnthropicClient

URL = "https://jobs.example/1"
USAGE = Usage(
    input_tokens=120, output_tokens=30, cache_read_input_tokens=800, cache_creation_input_tokens=40
)
RECORDED = TokenUsage(120, 30, 800, 40)
SEARCH = ToolUseBlock(type="tool_use", id="t1", name="search_jobs", input={"query": "python"})


class SdkMessages:
    """The SDK's `messages.create`, answering with the given SDK messages in turn."""

    def __init__(self, *replies: Message) -> None:
        self.messages = self
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **params: Any) -> Message:
        self.calls.append(params)
        return self.replies.pop(0)


async def turn(sdk: SdkMessages, toolbox: FakeToolbox, ledger: RecordingLedger) -> list[AgentEvent]:
    """One chat turn through the graph and a real AnthropicClient over `sdk`."""
    llm = AnthropicClient("key", "claude-haiku-5-5", purpose="chat", ledger=ledger, sdk=sdk)  # type: ignore[arg-type]
    return [e async for e in run_agent(llm, toolbox, "python?", [], "")]  # type: ignore[arg-type]


async def test_sdk_tool_round_runs_the_tool_and_returns_the_blocks_to_the_model() -> None:
    sdk = SdkMessages(
        sdk_message(
            ThinkingBlock(type="thinking", thinking="", signature="sig"),
            RedactedThinkingBlock(type="redacted_thinking", data="opaque"),
            TextBlock(type="text", text="Hledám."),
            SEARCH,
            stop_reason="tool_use",
            usage=USAGE,
        ),
        sdk_message(
            TextBlock(type="text", text=f"Zkus {URL}"), stop_reason="end_turn", usage=USAGE
        ),
    )
    toolbox, ledger = FakeToolbox(), RecordingLedger()

    events = await turn(sdk, toolbox, ledger)

    assert [e.type for e in events] == ["tool_call", "tool_result", "answer"]
    assert events[-1].data == {
        "text": f"Zkus {URL}",
        "unverified_urls": [],
        "cited_jobs": [named_job(URL)],
        "rounds": 2,
    }
    assert toolbox.calls == [("search_jobs", {"query": "python"})]
    assert sdk.calls[1]["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "text", "text": "Hledám."},
        {"type": "tool_use", "id": "t1", "name": "search_jobs", "input": {"query": "python"}},
    ]
    assert [record["usage"] for record in ledger.records] == [RECORDED, RECORDED]


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (
            sdk_message(
                SEARCH,
                stop_reason="refusal",
                stop_details=RefusalStopDetails(type="refusal", category="cyber"),
                usage=USAGE,
            ),
            loop.REFUSAL_MESSAGE,
        ),
        (
            sdk_message(
                TextBlock(type="text", text="Hle"), SEARCH, stop_reason="max_tokens", usage=USAGE
            ),
            loop.UNFINISHED_MESSAGE,
        ),
        (
            sdk_message(SEARCH, stop_reason="model_context_window_exceeded", usage=USAGE),
            loop.UNFINISHED_MESSAGE,
        ),
    ],
    ids=["refusal", "max_tokens", "context_window"],
)
async def test_sdk_refused_or_cut_off_reply_ends_the_turn_and_runs_no_tool(
    reply: Message, message: str
) -> None:
    sdk, toolbox, ledger = SdkMessages(reply), FakeToolbox(), RecordingLedger()

    events = await turn(sdk, toolbox, ledger)

    assert [(e.type, e.data) for e in events] == [("error", loop.error_event(message).data)]
    assert toolbox.calls == []
    assert len(sdk.calls) == 1
    assert [record["usage"] for record in ledger.records] == [RECORDED]
