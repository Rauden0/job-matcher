import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

import langsmith
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import StreamWriter
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from jobmatcher import telemetry
from jobmatcher.agent.citations import cited_urls
from jobmatcher.agent.loop import (
    BUDGET_MESSAGE,
    FINAL_ROUND_NOTE,
    LLM_ERROR_MESSAGE,
    REFUSAL_MESSAGE,
    TOOL_FAILURE_MESSAGE,
    UNFINISHED_MESSAGE,
    UNTRUSTED_CLOSE,
    UNTRUSTED_OPEN,
    AgentEvent,
    error_event,
)
from jobmatcher.agent.tools import CitedJob, Toolbox, describe, without_links
from jobmatcher.config import get_settings
from jobmatcher.errors import BudgetExceeded, LLMError, ToolError
from jobmatcher.llm import CUT_OFF, REFUSAL, LLMClient, stop_reason_of
from jobmatcher.logs import get_logger
from jobmatcher.untrusted import strip_role_markers

log = get_logger(__name__)

MAX_ERROR_CHARS = 300
# What stays of an earlier search hit: enough to tell it apart, look it up again and cite it.
_HIT_KEYS = ("job_id", "title", "company", "url", "where", "group")

# LangGraph traces to LangSmith whenever a LANGSMITH_* / LANGCHAIN_* variable says so, and a
# trace holds the whole state: messages, posting text and CV data. Explicit wins over the env.
langsmith.configure(enabled=False)


class AgentState(TypedDict):
    """Plain JSON-like data only, so a checkpointer can persist it; collaborators live in
    `AgentContext`. `round` counts finished tool rounds."""

    messages: list[dict[str, Any]]
    round: int
    seen_urls: list[str]
    error: NotRequired[str]


@dataclass(frozen=True, slots=True)
class AgentContext:
    llm: LLMClient
    toolbox: Toolbox
    system: str
    max_rounds: int
    # Calls of one round run one after another: the tools share the request's DB session.
    max_calls_per_round: int
    compact_chars: int


def _block(block: Any, key: str) -> Any:
    return block[key] if isinstance(block, dict) else getattr(block, key)


def recursion_limit(max_rounds: int) -> int:
    """A model and a tools step per tool round and the final model step, plus one: LangGraph
    raises once the step count reaches the limit, even on the step that ends the run."""
    return 2 * max_rounds + 2


def with_profile(
    question: str, profile_summary: str, edits: str = ""
) -> str | list[dict[str, Any]]:
    """The user's turn, behind their CV profile and the edits of their profile when there are
    any. The profile is read out of an uploaded file and the edits are typed by the user, so
    both are data like posting text and never part of the system prompt."""
    parts = [
        *([f"CV profile: {profile_summary}"] if profile_summary else []),
        *([f"Profile edited by the user: {edits}"] if edits else []),
    ]
    if not parts:
        return question
    profile = untrusted(without_links("\n".join(parts)))
    return [{"type": "text", "text": profile}, {"type": "text", "text": question}]


async def run_turn(
    llm: LLMClient,
    toolbox: Toolbox,
    system: str,
    question: str | list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> AsyncIterator[AgentEvent]:
    state: AgentState = {
        "messages": [*history, {"role": "user", "content": question}],
        "round": 0,
        "seen_urls": [],
    }
    s = get_settings()
    context = AgentContext(
        llm,
        toolbox,
        system,
        s.agent_max_rounds,
        s.agent_max_calls_per_round,
        s.agent_compact_chars,
    )
    stream = GRAPH.astream(
        state,
        {"recursion_limit": recursion_limit(context.max_rounds)},
        context=context,
        stream_mode="custom",
    )
    try:
        async for event in stream:
            if isinstance(event, AgentEvent):
                yield event
    except GraphRecursionError as exc:
        log.warning("agent stopped: %s", exc)
        yield error_event(UNFINISHED_MESSAGE)
    except Exception as exc:  # noqa: BLE001 - a node bug must not cut the stream
        # The type only: messages can quote posting text, the prompt or the provider reply.
        log.error("agent failed: %s", type(exc).__name__)
        yield error_event(UNFINISHED_MESSAGE)


async def _model(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    ctx, emit, round_no = runtime.context, runtime.stream_writer, state["round"]
    # On the last round tool use is disabled, so the model must answer with what it has.
    last_round = round_no >= ctx.max_rounds
    try:
        response = await ctx.llm.create_message(
            system=ctx.system,
            messages=state["messages"],
            tools=ctx.toolbox.definitions(),
            tool_choice={"type": "none"} if last_round else {"type": "auto"},
        )
    except BudgetExceeded as exc:
        return _stop(emit, BUDGET_MESSAGE, round_no, exc)
    except LLMError as exc:
        return _stop(emit, LLM_ERROR_MESSAGE, round_no, exc)
    # An error event is never cached, and a cut-off reply's tool calls are not run.
    stop_reason = stop_reason_of(response)
    if stop_reason == REFUSAL:
        return _stop(emit, REFUSAL_MESSAGE, round_no, stop_reason)
    if stop_reason in CUT_OFF:
        return _stop(emit, UNFINISHED_MESSAGE, round_no, stop_reason)
    content = list(_block(response, "content"))

    if not any(_block(b, "type") == "tool_use" for b in content):
        answer = "".join(_block(b, "text") for b in content if _block(b, "type") == "text")
        if not answer.strip():
            return _stop(emit, UNFINISHED_MESSAGE, round_no, "empty answer")
        cited, unverified = await _checked_links(ctx.toolbox, answer, set(state["seen_urls"]))
        data = {
            "text": answer,
            "unverified_urls": unverified,
            "cited_jobs": cited,
            "rounds": round_no + 1,
        }
        emit(AgentEvent("answer", data, read_jobs=dict(ctx.toolbox.read_jobs)))
        return {"messages": [*state["messages"], {"role": "assistant", "content": answer}]}
    if last_round:
        return _stop(emit, UNFINISHED_MESSAGE, round_no, "tool use on the last round")

    messages = (
        state["messages"]
        if ctx.llm.caches_prompts
        else _compact_old_results(state["messages"], ctx.compact_chars)
    )
    assistant = {"role": "assistant", "content": [_as_dict(b) for b in content]}
    return {"messages": [*messages, assistant]}


async def _tools(state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
    ctx, emit, round_no = runtime.context, runtime.stream_writer, state["round"]
    tool_uses = _pending_tool_uses(state)
    results: list[dict[str, Any]] = []
    for i, use in enumerate(tool_uses):
        try:
            results.append(await _run_call(ctx.toolbox, emit, i, use, ctx.max_calls_per_round))
        except (SQLAlchemyError, OSError) as exc:
            return _stop(emit, TOOL_FAILURE_MESSAGE, round_no, f"tool {use['name']} failed: {exc}")
    if round_no == ctx.max_rounds - 1:
        results.append({"type": "text", "text": FINAL_ROUND_NOTE})
    return {
        "messages": [*state["messages"], {"role": "user", "content": results}],
        "round": round_no + 1,
        "seen_urls": sorted({*state["seen_urls"], *ctx.toolbox.seen_urls}),
    }


async def _run_call(
    toolbox: Toolbox, emit: StreamWriter, index: int, use: dict[str, Any], max_calls: int
) -> dict[str, Any]:
    name, tool_input, use_id = use["name"], use["input"], use["id"]
    emit(AgentEvent("tool_call", {"name": name, "input": tool_input}))
    output, is_error = await _call_tool(toolbox, index, name, tool_input, use_id, max_calls)
    emit(
        AgentEvent(
            "tool_result",
            {
                "name": name,
                "is_error": is_error,
                "count": len(output) if isinstance(output, list) else None,
            },
        )
    )
    return {
        "type": "tool_result",
        "tool_use_id": use_id,
        "content": output if is_error else untrusted(output),
        "is_error": is_error,
    }


def _stop(emit: StreamWriter, message: str, round_no: int, reason: object) -> dict[str, Any]:
    log.warning("agent stopped in round %d: %s", round_no, reason)
    emit(error_event(message))
    return {"error": message}


def _pending_tool_uses(state: AgentState) -> list[dict[str, Any]]:
    last = state["messages"][-1]
    if last["role"] != "assistant" or isinstance(last["content"], str):
        return []
    return [b for b in last["content"] if b["type"] == "tool_use"]


def route_after_model(state: AgentState) -> str:
    return "tools" if _pending_tool_uses(state) else END


def route_after_tools(state: AgentState) -> str:
    return END if "error" in state else "model"


def build_graph() -> CompiledStateGraph[AgentState, AgentContext, AgentState, AgentState]:
    graph = StateGraph(AgentState, context_schema=AgentContext)
    graph.add_node("model", _model)
    graph.add_node("tools", _tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route_after_model, ["tools", END])
    graph.add_conditional_edges("tools", route_after_tools, ["model", END])
    return graph.compile(name="chat_agent")


async def _call_tool(
    toolbox: Toolbox, index: int, name: str, tool_input: Any, use_id: str, max_calls: int
) -> tuple[Any, bool]:
    with telemetry.tool_call(name, use_id, tool_input) as span:
        try:
            output, error = await _execute(toolbox, index, name, tool_input, max_calls)
        except (SQLAlchemyError, OSError) as exc:
            span.result(None, error=type(exc).__name__)
            raise
        span.result(output, error=error)
    return output, error is not None


async def _execute(
    toolbox: Toolbox, index: int, name: str, tool_input: Any, max_calls: int
) -> tuple[Any, str | None]:
    """The tool's output, or the message the model gets instead, and the error type if any."""
    if index >= max_calls:
        return "too many tool calls in one round; ask again next turn", "too_many_calls"
    try:
        return await toolbox.call(name, tool_input), None
    except ValidationError as exc:
        return _error_text(describe(exc)), type(exc).__name__
    except (ToolError, ValueError) as exc:
        return _error_text(str(exc)), type(exc).__name__


def _error_text(message: str) -> str:
    """Error messages can quote the tool name or arguments the model copied from posting text."""
    text = strip_role_markers(without_links(message))
    return text if len(text) <= MAX_ERROR_CHARS else text[:MAX_ERROR_CHARS] + "..."


def untrusted(output: Any) -> str:
    """Tool output marked as data: posting text is written by whoever published the ad. Role
    markers are removed and links in posting text are replaced, so the only links the model
    sees are the jobs' own `url` fields, the ones it may cite."""
    text = (
        output
        if isinstance(output, str)
        else json.dumps(without_links(output), default=str, ensure_ascii=False)
    )
    return f"{UNTRUSTED_OPEN}{strip_role_markers(text)}{UNTRUSTED_CLOSE}"


def _compact_old_results(
    messages: list[dict[str, Any]], compact_chars: int
) -> list[dict[str, Any]]:
    """Shorten tool results from earlier rounds. The model has already read them; keeping them
    whole makes every request re-send the full history, which quickly exceeds the per-minute
    token limits of free API tiers. A search result keeps what names and links every hit;
    anything else keeps its start, where a job's id, title and URL are."""
    return [_compact_message(message, compact_chars) for message in messages]


def _compact_message(message: dict[str, Any], compact_chars: int) -> dict[str, Any]:
    if message["role"] != "user" or isinstance(message["content"], str):
        return message
    return {
        **message,
        "content": [_compact_block(block, compact_chars) for block in message["content"]],
    }


def _compact_block(block: dict[str, Any], compact_chars: int) -> dict[str, Any]:
    content = block.get("content")
    if block.get("type") != "tool_result" or not isinstance(content, str):
        return block
    if len(content) <= compact_chars:
        return block
    hits = _compact_hits(content)
    if hits is not None:
        return {**block, "content": hits}
    closing = UNTRUSTED_CLOSE if content.endswith(UNTRUSTED_CLOSE) else ""
    return {**block, "content": content[:compact_chars] + " ...(truncated)" + closing}


def _compact_hits(content: str) -> str | None:
    """A search result cut to its hits' `_HIT_KEYS`, still JSON, so that compacting it again
    changes nothing; None for any other result."""
    if not (content.startswith(UNTRUSTED_OPEN) and content.endswith(UNTRUSTED_CLOSE)):
        return None
    try:
        hits = json.loads(content[len(UNTRUSTED_OPEN) : -len(UNTRUSTED_CLOSE)])
    except json.JSONDecodeError:
        return None
    if not isinstance(hits, list) or not all(isinstance(h, dict) and "url" in h for h in hits):
        return None
    kept = [{key: hit[key] for key in _HIT_KEYS if key in hit} for hit in hits]
    return f"{UNTRUSTED_OPEN}{json.dumps(kept, ensure_ascii=False)}{UNTRUSTED_CLOSE}"


def _as_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    match block.type:
        case "tool_use":
            return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
        case "thinking":
            return {"type": "thinking", "thinking": block.thinking, "signature": block.signature}
        case "redacted_thinking":
            return {"type": "redacted_thinking", "data": block.data}
    return {"type": "text", "text": block.text}


def _unverified(answer: str, seen: set[str]) -> list[str]:
    """URLs in the answer that no tool returned — a cheap hallucination check."""
    return [u for u in cited_urls(answer) if u not in seen]


async def _checked_links(
    toolbox: Toolbox, answer: str, seen: set[str]
) -> tuple[list[CitedJob], list[str]]:
    """The jobs the answer links, named as a tool returned them or else as the database has
    them, never by the answer's text; and the links that are no job, `_unverified` ones that
    are not open jobs either. A follow-up answered from history cites the jobs of earlier
    turns, which this turn's tools did not return; the history itself comes from the client,
    so the database decides."""
    unverified = _unverified(answer, seen)
    found = await _open_jobs(toolbox, unverified)
    named = {**toolbox.named_jobs, **found}
    cited = [named[url] for url in cited_urls(answer) if url in named]
    return cited, [url for url in unverified if url not in found]


async def _open_jobs(toolbox: Toolbox, urls: list[str]) -> dict[str, CitedJob]:
    """The open jobs at these URLs; none when the database cannot say, so they stay
    unverified."""
    if not urls:
        return {}
    try:
        return await toolbox.open_jobs(urls)
    except (SQLAlchemyError, OSError) as exc:
        log.warning("answer links unchecked: %s", type(exc).__name__)
        return {}


GRAPH = build_graph()
