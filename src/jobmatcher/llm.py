import asyncio
import json
import math
import re
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import lru_cache
from typing import Any, Protocol

import httpx
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from jobmatcher import telemetry
from jobmatcher.budget.guard import BudgetGuard, Purpose, get_budget_guard
from jobmatcher.budget.ledger import get_usage_ledger
from jobmatcher.budget.pricing import TokenUsage
from jobmatcher.config import Provider, Settings, get_settings
from jobmatcher.errors import ExtractionError, LLMError, ModelUnpriced
from jobmatcher.logs import get_logger
from jobmatcher.observability import LlmCall, Stopwatch, UsageMeter

log = get_logger(__name__)

EPHEMERAL = {"type": "ephemeral"}
_ERROR_CODE = re.compile(r"[\w.-]{1,64}")
_FENCE = re.compile(r"^```[\w-]*\s*|\s*```$")
_NUMBER_UNIT = r"(\d+(?:\.\d+)?)(h|ms|m|s)"
# Groq writes the wait as Go durations: "19.79s", "590ms", "7m12.48s".
_RETRY_HINT = re.compile(rf"try again in ((?:{_NUMBER_UNIT})+)")
_UNIT_S = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
# These answer `thinking: {"type": "disabled"}` with a 400 at every effort; Claude Haiku 5.5
# accepts it at effort high or below.
THINKING_ALWAYS_ON = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-", "claude-mythos-")
THINKING_OFF_EFFORTS = ("low", "medium", "high")
REFUSAL = "refusal"
# Stop reasons that leave the reply unfinished, a tool call in it possibly half written.
CUT_OFF = frozenset({"max_tokens", "model_context_window_exceeded"})
# Chat Completions finish reasons in the Anthropic terms the callers branch on.
_FINISH_REASONS = {"length": "max_tokens", "content_filter": REFUSAL}


class LLMClient(Protocol):
    model: str
    caches_prompts: bool

    async def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 512
    ) -> str: ...

    async def create_message(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: dict[str, str] | None = None,
        max_tokens: int = 4096,
    ) -> Any: ...


def strip_fences(raw: str) -> str:
    """Drops the Markdown code fence some models wrap JSON in despite the schema."""
    return _FENCE.sub("", raw.strip())


def stop_reason_of(response: Any) -> str | None:
    """Why the model stopped, from an SDK message or a `create_message` dict."""
    if isinstance(response, dict):
        return response.get("stop_reason")
    return getattr(response, "stop_reason", None)


def _require_complete(stop_reason: str | None) -> None:
    """A refused or cut-off reply is no answer, and asking again would pay for the same one."""
    if stop_reason == REFUSAL or stop_reason in CUT_OFF:
        raise ExtractionError(f"LLM reply unusable: stop_reason={stop_reason}")


async def complete_validated[T](
    llm: LLMClient,
    *,
    system: str,
    user: str,
    schema: dict[str, Any],
    max_tokens: int,
    parse: Callable[[str], T],
) -> T:
    """Asks for JSON and parses it; an answer `parse` rejects is asked for once more, with the
    validation error, before it raises `ExtractionError`. A refused or cut-off reply raises
    it at once, from `complete_json`."""
    error: str | None = None
    for _ in range(2):
        prompt = user if error is None else f"{user}\n\nPrevious output was invalid: {error}"
        raw = await llm.complete_json(
            system=system, user=prompt, schema=schema, max_tokens=max_tokens
        )
        try:
            return parse(raw)
        except ValidationError as exc:
            error = str(exc)[:500]
    raise ExtractionError(f"invalid LLM output after retry: {error}")


class UsageRecorder(Protocol):
    async def record(
        self,
        *,
        purpose: str,
        model: str,
        usage: TokenUsage,
        client_id: str | None = None,
        estimated: bool = False,
    ) -> float: ...


class _Observed:
    def __init__(
        self,
        model: str,
        purpose: Purpose,
        ledger: UsageRecorder | None,
        guard: BudgetGuard | None,
        client_id: str | None,
        meter: UsageMeter | None,
        estimate_chars_per_token: float | None,
    ) -> None:
        self.model = model
        self.purpose = purpose
        self.ledger = ledger
        self.guard = guard
        self.client_id = client_id
        self.meter = meter
        if estimate_chars_per_token is None:
            estimate_chars_per_token = get_settings().llm_estimate_chars_per_token
        self.estimate_chars_per_token = estimate_chars_per_token

    async def _before(self) -> None:
        if self.guard is not None:
            await self.guard.check(self.purpose)

    async def _after(self, watch: Stopwatch, usage: TokenUsage | None) -> None:
        tokens = usage or TokenUsage(0, 0)
        call = LlmCall(
            purpose=self.purpose,
            model=self.model,
            latency_s=watch.elapsed_s,
            input_tokens=tokens.prompt_tokens,
            output_tokens=tokens.output_tokens,
            ok=usage is not None,
        )
        latency_ms = round(call.latency_s * 1000)
        log.info(
            "llm_call purpose=%s model=%s ok=%s latency_ms=%d input_tokens=%d output_tokens=%d",
            call.purpose,
            call.model,
            call.ok,
            latency_ms,
            call.input_tokens,
            call.output_tokens,
            extra={
                "event": "llm_call",
                "purpose": call.purpose,
                "model": call.model,
                "ok": call.ok,
                "latency_ms": latency_ms,
                "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens,
            },
        )
        if self.meter is not None:
            self.meter.add(call)
        if usage is not None and self.ledger is not None:
            await _uncancellable(self._record(self.ledger, usage))

    async def _cancelled(
        self, watch: Stopwatch, request: dict[str, Any], span: telemetry.LlmSpan
    ) -> None:
        """Charges a call cancelled before its answer (the client went away, the chat deadline
        passed) at an estimate. The provider may still finish and bill it, and a call left out
        of the ledger would let a client spend past the budget and its caps by disconnecting."""
        await self._after(watch, None)
        usage = estimate_usage(request, self.estimate_chars_per_token)
        span.estimate(usage)
        log.info(
            "llm_call_cancelled purpose=%s model=%s estimated_input_tokens=%d "
            "estimated_output_tokens=%d",
            self.purpose,
            self.model,
            usage.input_tokens,
            usage.output_tokens,
            extra={
                "event": "llm_call_cancelled",
                "purpose": self.purpose,
                "model": self.model,
                "estimated_input_tokens": usage.input_tokens,
                "estimated_output_tokens": usage.output_tokens,
            },
        )
        if self.ledger is not None:
            await _uncancellable(self._record(self.ledger, usage, estimated=True))

    async def _record(
        self, ledger: UsageRecorder, usage: TokenUsage, *, estimated: bool = False
    ) -> None:
        # The call is already paid for; losing its answer over a ledger outage would cost twice.
        try:
            await ledger.record(
                purpose=self.purpose,
                model=self.model,
                usage=usage,
                client_id=self.client_id,
                estimated=estimated,
            )
        except (SQLAlchemyError, OSError) as exc:
            log.error(
                "llm_usage_write_failed purpose=%s model=%s error=%s",
                self.purpose,
                self.model,
                type(exc).__name__,
                extra={
                    "event": "llm_usage_write_failed",
                    "purpose": self.purpose,
                    "model": self.model,
                    "error": type(exc).__name__,
                },
            )


# Usage writes run as tasks of their own, so that cancelling the call that started one cannot
# stop it; the set holds each task until it is done (the loop keeps only weak references).
_usage_writes: set[asyncio.Task[None]] = set()


async def _uncancellable(write: Coroutine[Any, Any, None]) -> None:
    """Awaits `write`; cancelling the caller (once, as asyncio does, or on every await, as an
    anyio cancel scope does) stops the wait, never the write."""
    task = asyncio.create_task(write)
    _usage_writes.add(task)
    task.add_done_callback(_usage_writes.discard)
    await asyncio.shield(task)


def estimate_usage(request: dict[str, Any], chars_per_token: float) -> TokenUsage:
    """A cancelled call's usage, erring high: the whole request as uncached input, and
    `max_tokens` of output, which the provider may still generate after the client left."""
    return TokenUsage(
        input_tokens=_estimate_tokens(_as_sent(request), chars_per_token),
        output_tokens=int(request.get("max_tokens") or 0),
    )


def estimate_rejected_usage(
    request: dict[str, Any], failed_generation: str, chars_per_token: float
) -> TokenUsage:
    """A rejected attempt's usage, erring high: the whole request as uncached input, and as
    output the generation the error quotes; none when it quotes none."""
    return TokenUsage(
        input_tokens=_estimate_tokens(_as_sent(request), chars_per_token),
        output_tokens=_estimate_tokens(failed_generation, chars_per_token),
    )


def _estimate_tokens(text: str, chars_per_token: float) -> int:
    return math.ceil(len(text) / chars_per_token)


def _as_sent(request: dict[str, Any]) -> str:
    return json.dumps(request, ensure_ascii=False, default=_as_json)


def _as_json(value: Any) -> Any:
    """SDK content blocks (pydantic models) as dicts, anything else as its text."""
    dump = getattr(value, "model_dump", None)
    return dump() if callable(dump) else str(value)


def no_thinking(model: str, effort: str) -> dict[str, Any]:
    """The `thinking` parameter that turns thinking off, where the model and effort accept it;
    elsewhere none, and the model thinks adaptively within `max_tokens`."""
    if effort not in THINKING_OFF_EFFORTS or model.startswith(THINKING_ALWAYS_ON):
        return {}
    return {"thinking": {"type": "disabled"}}


@lru_cache
def anthropic_sdk(
    api_key: str, timeout_s: float, max_retries: int, connect_timeout_s: float
) -> Any:
    """One SDK client, and so one connection pool, per process and key. The SDK's own default
    waits up to 10 minutes per attempt and retries timeouts."""
    from anthropic import AsyncAnthropic, Timeout

    return AsyncAnthropic(
        api_key=api_key,
        timeout=Timeout(timeout_s, connect=connect_timeout_s),
        max_retries=max_retries,
    )


def _anthropic_errors() -> tuple[type[Exception], ...]:
    try:
        from anthropic import APIError
    except ImportError:
        return ()
    return (APIError,)


class AnthropicClient(_Observed):
    caches_prompts = True

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        purpose: Purpose = "extraction",
        effort: str = "low",
        ledger: UsageRecorder | None = None,
        guard: BudgetGuard | None = None,
        client_id: str | None = None,
        meter: UsageMeter | None = None,
        sdk: Any = None,
        timeout_s: float | None = None,
        max_retries: int | None = None,
        estimate_chars_per_token: float | None = None,
    ) -> None:
        super().__init__(model, purpose, ledger, guard, client_id, meter, estimate_chars_per_token)
        if sdk is None:
            s = get_settings()
            sdk = anthropic_sdk(
                api_key,
                s.llm_timeout_s if timeout_s is None else timeout_s,
                s.llm_max_retries if max_retries is None else max_retries,
                s.llm_connect_timeout_s,
            )
        self._client = sdk
        self.effort = effort
        self._errors = _anthropic_errors()

    async def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 512
    ) -> str:
        response = await self._send(
            max_tokens=max_tokens,
            system=system,
            **no_thinking(self.model, self.effort),
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": schema},
            },
            messages=[{"role": "user", "content": user}],
        )
        _require_complete(stop_reason_of(response))
        return _text(response)

    async def create_message(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: dict[str, str] | None = None,
        max_tokens: int = 4096,
    ) -> Any:
        return await self._send(
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": EPHEMERAL}],
            messages=messages,
            tools=_cached_tools(tools),
            tool_choice=tool_choice or {"type": "auto"},
            output_config={"effort": self.effort},
            cache_control=EPHEMERAL,
        )

    async def _send(self, **params: Any) -> Any:
        with telemetry.llm_call(
            "anthropic", self.model, purpose=self.purpose, max_tokens=params.get("max_tokens")
        ) as span:
            await self._before()
            span.prompt(params["messages"], system=params.get("system"))
            watch = Stopwatch()
            try:
                response = await self._client.messages.create(model=self.model, **params)
            except self._errors as exc:
                await self._after(watch, None)
                raise anthropic_error("anthropic", exc) from exc
            except asyncio.CancelledError:
                await self._cancelled(watch, params, span)
                raise
            usage = usage_of(response)
            span.response(
                usage,
                model=getattr(response, "model", None),
                response_id=getattr(response, "id", None),
                finish_reason=getattr(response, "stop_reason", None),
                output=response.content,
            )
            await self._after(watch, usage)
        return response


def usage_of(response: Any) -> TokenUsage:
    usage = response.usage
    return TokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
        cache_write_tokens=getattr(usage, "cache_creation_input_tokens", None) or 0,
    )


def _text(response: Any) -> str:
    return "".join(block.text for block in response.content if block.type == "text")


def _cached_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not tools:
        return tools
    return [*tools[:-1], {**tools[-1], "cache_control": EPHEMERAL}]


class OpenAICompatClient(_Observed):
    """Chat Completions client (Ollama, Groq, Gemini, ...).

    The rest of the code speaks Anthropic-style messages and content blocks; this class
    translates them to the OpenAI wire format and back, so the agent loop stays unchanged.
    """

    caches_prompts = False

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float | None = None,
        *,
        purpose: Purpose = "extraction",
        structured_output: bool = True,
        reasoning_effort: str = "",
        ledger: UsageRecorder | None = None,
        guard: BudgetGuard | None = None,
        client_id: str | None = None,
        meter: UsageMeter | None = None,
        http: httpx.AsyncClient | None = None,
        attempts: int | None = None,
        max_rate_limit_wait_s: float | None = None,
        estimate_chars_per_token: float | None = None,
    ) -> None:
        super().__init__(model, purpose, ledger, guard, client_id, meter, estimate_chars_per_token)
        s = get_settings()
        self.base_url = base_url
        if http is None:
            http = _http_client(base_url, api_key, s.llm_timeout_s if timeout is None else timeout)
        self._http = http
        self.attempts = s.llm_openai_attempts if attempts is None else attempts
        self.max_rate_limit_wait_s = (
            s.llm_max_rate_limit_wait_s if max_rate_limit_wait_s is None else max_rate_limit_wait_s
        )
        self.structured_output = structured_output
        self.reasoning_effort = reasoning_effort

    async def _chat(
        self, payload: dict[str, Any], attempts: int | None = None
    ) -> tuple[dict[str, Any], str | None]:
        """The reply's message and why the model stopped."""
        with telemetry.llm_call(
            telemetry.provider_of(self.base_url),
            self.model,
            purpose=self.purpose,
            max_tokens=payload.get("max_tokens"),
            base_url=self.base_url,
        ) as span:
            await self._before()
            span.prompt(payload["messages"])
            watch = Stopwatch()
            try:
                extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
                body = await self._post_with_retries(
                    {"model": self.model, **extra, **payload}, attempts or self.attempts, span
                )
                choice: dict[str, Any] = body["choices"][0]
                message: dict[str, Any] = choice["message"]
            except LLMError:
                await self._after(watch, None)
                raise
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                await self._after(watch, None)
                raise LLMError(f"{type(exc).__name__} from LLM") from exc
            except asyncio.CancelledError:
                await self._cancelled(watch, payload, span)
                raise
            usage = _openai_usage(body)
            span.response(
                usage,
                model=body.get("model"),
                response_id=body.get("id"),
                finish_reason=choice.get("finish_reason"),
                output=[message],
            )
            await self._after(watch, usage)
        return message, _openai_stop_reason(choice)

    async def _post_with_retries(
        self, payload: dict[str, Any], attempts: int, span: telemetry.LlmSpan
    ) -> Any:
        for attempt in range(attempts):
            response = await self._http.post("/chat/completions", json=payload)
            retryable = attempt < attempts - 1
            # Groq validates generated tool arguments against the schema and answers 400
            # "tool_use_failed" when the model produced invalid ones; sampling again usually
            # succeeds.
            rejected = response.status_code == 400 and "tool_use_failed" in response.text
            if rejected:
                await self._rejected(payload, response, span)
            if rejected and retryable:
                continue
            # Free tiers have tight per-minute token limits; waiting is better than failing.
            # A 429 is not billed, so it is not charged.
            delay = _retry_delay(response) if response.status_code == 429 and retryable else None
            if delay is not None and delay <= self.max_rate_limit_wait_s:
                await asyncio.sleep(delay + 0.5)
                continue
            if response.is_error:
                raise _status_error(response)
            return response.json()
        raise LLMError(f"no answer after {attempts} attempts")

    async def _rejected(
        self, request: dict[str, Any], response: httpx.Response, span: telemetry.LlmSpan
    ) -> None:
        """Charges an attempt Groq rejected with tool_use_failed at an estimate. Groq bills the
        generation it ran, but its error body carries no `usage`."""
        usage = estimate_rejected_usage(
            request, _failed_generation(response), self.estimate_chars_per_token
        )
        span.estimate(usage)
        log.info(
            "llm_attempt_rejected purpose=%s model=%s code=tool_use_failed "
            "estimated_input_tokens=%d estimated_output_tokens=%d",
            self.purpose,
            self.model,
            usage.input_tokens,
            usage.output_tokens,
            extra={
                "event": "llm_attempt_rejected",
                "purpose": self.purpose,
                "model": self.model,
                "code": "tool_use_failed",
                "estimated_input_tokens": usage.input_tokens,
                "estimated_output_tokens": usage.output_tokens,
            },
        )
        if self.ledger is not None:
            await _uncancellable(self._record(self.ledger, usage, estimated=True))

    async def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 512
    ) -> str:
        instructions = f"{system}\nReturn only JSON matching this schema:\n{json.dumps(schema)}"
        payload: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": user},
            ],
        }
        if self.structured_output:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema},
            }
        message, stop_reason = await self._chat(payload)
        _require_complete(stop_reason)
        return str(message.get("content") or "")

    async def create_message(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: dict[str, str] | None = None,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, *to_openai_messages(messages)],
        }
        # Some providers (Groq) reject a response that still calls a tool when tool_choice is
        # "none", so on the final round the tools are not offered at all.
        choice = (tool_choice or {"type": "auto"})["type"]
        if tools and choice != "none":
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
            payload["tool_choice"] = choice
        message, stop_reason = await self._chat(payload)
        return {**from_openai_message(message), "stop_reason": stop_reason}


@lru_cache
def _http_client(base_url: str, api_key: str, timeout: float) -> httpx.AsyncClient:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.AsyncClient(base_url=base_url, headers=headers, timeout=timeout)


def anthropic_error(prefix: str, exc: Exception) -> LLMError:
    status = getattr(exc, "status_code", None)
    message = f"{prefix}: {type(exc).__name__}"
    if status is not None:
        message += f" {status}"
    return LLMError(_with_code(message, getattr(exc, "body", None)), status)


def _status_error(response: httpx.Response) -> LLMError:
    try:
        body = response.json()
    except ValueError:
        body = None
    return LLMError(_with_code(f"{response.status_code} from LLM", body), response.status_code)


def _failed_generation(response: httpx.Response) -> str:
    """The rejected generation, which Groq quotes in the error body as `failed_generation`."""
    try:
        body = response.json()
    except ValueError:
        return ""
    error = body.get("error") if isinstance(body, dict) else None
    generated = error.get("failed_generation") if isinstance(error, dict) else None
    return generated if isinstance(generated, str) else ""


def _with_code(message: str, body: object) -> str:
    # Provider error bodies can quote the prompt or the generated text (Groq's
    # failed_generation), and LLMError messages are logged, so only the error code is kept.
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return message
    for key in ("code", "type"):
        value = error.get(key)
        if isinstance(value, str) and _ERROR_CODE.fullmatch(value):
            return f"{message} ({value})"
    return message


def _openai_stop_reason(choice: dict[str, Any]) -> str | None:
    if choice["message"].get("refusal"):
        return REFUSAL
    reason = choice.get("finish_reason")
    if not isinstance(reason, str):
        return None
    return _FINISH_REASONS.get(reason, reason)


def _openai_usage(body: dict[str, Any]) -> TokenUsage:
    usage = body.get("usage") or {}
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return TokenUsage(
        input_tokens=int(usage.get("prompt_tokens") or 0) - cached,
        output_tokens=int(usage.get("completion_tokens") or 0),
        cache_read_tokens=cached,
    )


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for msg in messages for entry in _to_openai(msg)]


def _to_openai(msg: dict[str, Any]) -> list[dict[str, Any]]:
    content = msg["content"]
    if isinstance(content, str):
        return [{"role": msg["role"], "content": content}]
    texts = [b["text"] for b in content if b["type"] == "text"]
    tool_results = [b for b in content if b["type"] == "tool_result"]
    if tool_results:
        out = [
            {"role": "tool", "tool_call_id": r["tool_use_id"], "content": r["content"]}
            for r in tool_results
        ]
        return out + ([{"role": "user", "content": "\n".join(texts)}] if texts else [])
    entry: dict[str, Any] = {"role": msg["role"], "content": "\n".join(texts) or None}
    tool_uses = [b for b in content if b["type"] == "tool_use"]
    if tool_uses:
        entry["tool_calls"] = [
            {
                "id": u["id"],
                "type": "function",
                "function": {"name": u["name"], "arguments": json.dumps(u["input"])},
            }
            for u in tool_uses
        ]
    return [entry]


def from_openai_message(message: dict[str, Any]) -> dict[str, Any]:
    try:
        return _from_openai_message(message)
    except (KeyError, TypeError, AttributeError) as exc:
        raise LLMError(f"malformed message from the model: {type(exc).__name__}") from exc


def _from_openai_message(message: dict[str, Any]) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    for i, call in enumerate(message.get("tool_calls") or []):
        arguments = call["function"].get("arguments") or "{}"
        try:
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            parsed = {}
        blocks.append(
            {
                "type": "tool_use",
                # Some local servers omit ids; the loop needs one to pair results with calls.
                "id": call.get("id") or f"call_{i}",
                "name": call["function"]["name"],
                "input": parsed,
            }
        )
    return {"content": blocks}


def get_llm(
    purpose: Purpose = "extraction",
    client_id: str | None = None,
    meter: UsageMeter | None = None,
) -> LLMClient | None:
    """The configured client for a purpose, or None when Anthropic has no API key."""
    s = get_settings()
    provider, base_url, api_key, model = chat_target(s) if purpose == "chat" else _target(s)

    ledger = get_usage_ledger()
    guard = get_budget_guard()
    if provider == "openai_compat":
        return OpenAICompatClient(
            base_url,
            model,
            api_key,
            s.llm_timeout_s,
            purpose=purpose,
            structured_output=s.llm_structured_output,
            reasoning_effort=s.llm_reasoning_effort,
            ledger=ledger,
            guard=guard,
            client_id=client_id,
            meter=meter,
        )
    if not api_key:
        return None
    return AnthropicClient(
        api_key,
        model,
        purpose=purpose,
        effort=s.chat_effort() if purpose == "chat" else s.llm_effort,
        ledger=ledger,
        guard=guard,
        client_id=client_id,
        meter=meter,
        timeout_s=s.llm_timeout_s,
        max_retries=s.llm_max_retries,
    )


def require_priced_models(s: Settings) -> None:
    """Refuses to start when a model that will be called has no price, since its calls would be
    recorded at $0 and the budget cap would never stop them. A model served by a local Ollama
    is free."""
    table = s.price_table()
    chat = chat_target(s)
    unpriced: list[str] = []
    for provider, base_url, api_key, model in {_target(s), chat}:
        if provider == "openai_compat" and telemetry.provider_of(base_url) == "ollama":
            continue
        if provider == "anthropic" and not api_key:
            continue
        unpriced += table.missing([model])
    if unpriced:
        raise ModelUnpriced(
            f"no price for {', '.join(sorted(set(unpriced)))} in {s.llm_prices_file}: add the "
            "model there (USD per million tokens) or change LLM_MODEL / CHAT_LLM_MODEL"
        )


def _target(s: Settings) -> tuple[Provider, str, str, str]:
    return s.llm_provider, s.llm_base_url, s.llm_api_key.get_secret_value(), s.llm_model


def chat_target(s: Settings) -> tuple[Provider, str, str, str]:
    chat_key = s.chat_llm_api_key.get_secret_value()
    chat_provider = s.chat_llm_provider
    if chat_provider != "" and chat_provider != s.llm_provider:
        return chat_provider, s.chat_llm_base_url, chat_key, s.chat_llm_model
    provider, base_url, api_key, model = _target(s)
    # The base key only follows the base URL: a different chat host never receives it.
    if s.chat_llm_base_url not in ("", base_url):
        base_url, api_key = s.chat_llm_base_url, ""
    return provider, base_url, chat_key or api_key, s.chat_llm_model or model


def _retry_delay(response: httpx.Response) -> float:
    """Seconds to wait after a 429: the Retry-After header, else the 'try again in 7m12.4s'
    hint some providers only put in the message body, else 10."""
    header = _retry_after_s(response.headers.get("retry-after", ""))
    if header is not None:
        return header
    match = _RETRY_HINT.search(response.text)
    if match is None:
        return 10.0
    return sum(float(n) * _UNIT_S[unit] for n, unit in re.findall(_NUMBER_UNIT, match.group(1)))


def _retry_after_s(value: str) -> float | None:
    """Retry-After is either delay-seconds or an HTTP date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())
