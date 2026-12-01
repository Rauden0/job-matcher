import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass(frozen=True, slots=True)
class LlmCall:
    purpose: str
    model: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    ok: bool


@dataclass(slots=True)
class UsageMeter:
    calls: list[LlmCall] = field(default_factory=list)

    def add(self, call: LlmCall) -> None:
        self.calls.append(call)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)


class Stopwatch:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self._start
