import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Literal, Protocol

from jobmatcher.budget.ledger import Spend, day_start, get_usage_ledger, month_start, utc_now
from jobmatcher.config import get_settings
from jobmatcher.errors import BudgetExceeded

Purpose = Literal["extraction", "chat"]
DAYS_PER_MONTH = 30


class SpendSource(Protocol):
    async def spend(self, month: datetime, day: datetime) -> Spend: ...


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    """`extraction_share` of the month is reserved for extraction and the rest for chat, so
    that chat traffic cannot stop extraction; chat also has a daily cap."""

    monthly_usd: float
    extraction_share: float = 0.6
    chat_daily_usd: float | None = None
    # Without a daily cap, a day's chat may spend this many times an even day's share of chat's
    # part of the month: room for a busy day, while a flood needs two weeks to use the month up.
    chat_daily_burst: float = 2.0

    def limit_for(self, purpose: Purpose) -> float:
        share = self.extraction_share if purpose == "extraction" else 1 - self.extraction_share
        return self.monthly_usd * share

    def chat_daily_limit(self) -> float:
        if self.chat_daily_usd is not None:
            return self.chat_daily_usd
        return self.limit_for("chat") / DAYS_PER_MONTH * self.chat_daily_burst


class BudgetGuard:
    """Raises `BudgetExceeded` once a purpose has spent its share of this month, the month's
    spend reaches the whole budget, or chat has spent its daily cap.

    The spend is cached for `ttl_s` per instance; `get_budget_guard` shares one per process,
    so a cap can overshoot by about what is spent in one TTL (times the number of processes)
    before calls stop.
    """

    def __init__(
        self,
        ledger: SpendSource,
        policy: BudgetPolicy,
        now: Callable[[], datetime] = utc_now,
        *,
        ttl_s: float | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ledger = ledger
        self.policy = policy
        self.now = now
        self.ttl_s = get_settings().budget_spend_cache_ttl_s if ttl_s is None else ttl_s
        self.monotonic = monotonic
        self._cached: tuple[tuple[datetime, datetime], float, Spend] | None = None

    async def check(self, purpose: Purpose) -> None:
        await self.headroom(purpose)

    async def headroom(self, purpose: Purpose) -> float:
        """What is left for `purpose` under every cap that applies to it; raises
        `BudgetExceeded` at none."""
        now = self.now()
        spend = await self._spend(month_start(now), day_start(now))
        caps = [
            (purpose, spend.month.get(purpose, 0.0), self.policy.limit_for(purpose)),
            ("monthly", spend.total, self.policy.monthly_usd),
        ]
        if purpose == "chat":
            today = spend.today.get("chat", 0.0)
            caps.append(("daily chat", today, self.policy.chat_daily_limit()))
        for name, spent, limit in caps:
            if spent >= limit:
                raise BudgetExceeded(name, spent, limit)
        return min(limit - spent for _, spent, limit in caps)

    async def _spend(self, month: datetime, day: datetime) -> Spend:
        at = self.monotonic()
        if self._cached is not None:
            window, read_at, spend = self._cached
            if window == (month, day) and at - read_at < self.ttl_s:
                return spend
        spend = await self.ledger.spend(month, day)
        self._cached = ((month, day), at, spend)
        return spend


@lru_cache
def get_budget_guard() -> BudgetGuard:
    s = get_settings()
    policy = BudgetPolicy(
        s.llm_monthly_budget_usd,
        s.llm_extraction_budget_share,
        s.llm_chat_daily_budget_usd,
        s.llm_chat_daily_burst,
    )
    return BudgetGuard(get_usage_ledger(), policy)
