from datetime import UTC, datetime

import pytest

from jobmatcher.budget.guard import BudgetGuard, BudgetPolicy
from jobmatcher.budget.ledger import Spend, day_start, month_start
from jobmatcher.errors import BudgetExceeded

NOW = datetime(2026, 11, 26, 13, 30, tzinfo=UTC)


class FixedSpend:
    def __init__(self, chat: float = 0.0, extraction: float = 0.0, today: float = 0.0) -> None:
        self.month = {"chat": chat, "extraction": extraction}
        self.today = {"chat": today}
        self.windows: list[tuple[datetime, datetime]] = []

    async def spend(self, month: datetime, day: datetime) -> Spend:
        self.windows.append((month, day))
        return Spend(dict(self.month), dict(self.today))


def guard(spend: FixedSpend, policy: BudgetPolicy | None = None) -> BudgetGuard:
    return BudgetGuard(spend, policy or BudgetPolicy(40.0, extraction_share=0.6), lambda: NOW)


def test_period_starts() -> None:
    assert month_start(NOW) == datetime(2026, 11, 1, tzinfo=UTC)
    assert day_start(NOW) == datetime(2026, 11, 26, tzinfo=UTC)


async def test_guard_reads_spend_since_the_month_and_the_day_started() -> None:
    spend = FixedSpend()
    await guard(spend).check("chat")
    assert spend.windows == [
        (datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 11, 26, tzinfo=UTC))
    ]


async def test_extraction_stops_at_its_share() -> None:
    with pytest.raises(BudgetExceeded) as exc:
        await guard(FixedSpend(extraction=24.0)).check("extraction")
    assert exc.value.limit_usd == pytest.approx(24.0)


async def test_chat_cannot_spend_the_share_reserved_for_extraction() -> None:
    reserved = guard(FixedSpend(chat=16.0))
    with pytest.raises(BudgetExceeded) as exc:
        await reserved.check("chat")
    assert exc.value.limit_usd == pytest.approx(16.0)
    assert await reserved.headroom("extraction") == pytest.approx(24.0)


async def test_chat_spend_does_not_stop_extraction() -> None:
    assert await guard(FixedSpend(chat=15.0, extraction=10.0)).headroom(
        "extraction"
    ) == pytest.approx(14.0)


@pytest.mark.parametrize(
    ("purpose", "chat", "extraction"), [("chat", 15.5, 24.5), ("extraction", 16.5, 23.5)]
)
async def test_the_whole_month_caps_a_purpose_after_the_other_overshot(
    purpose: str, chat: float, extraction: float
) -> None:
    with pytest.raises(BudgetExceeded) as exc:
        await guard(FixedSpend(chat=chat, extraction=extraction)).check(purpose)  # type: ignore[arg-type]
    assert exc.value.limit_usd == pytest.approx(40.0)


async def test_chat_stops_at_its_daily_cap_until_the_next_day() -> None:
    # Twice an even day's share of chat's $16: $1.07.
    with pytest.raises(BudgetExceeded) as exc:
        await guard(FixedSpend(chat=1.1, today=1.1)).check("chat")
    assert exc.value.limit_usd == pytest.approx(40.0 * 0.4 / 30 * 2)
    await guard(FixedSpend(chat=1.1, today=0.0)).check("chat")
    await guard(FixedSpend(extraction=5.0)).check("extraction")


async def test_daily_cap_can_be_set_explicitly() -> None:
    policy = BudgetPolicy(40.0, extraction_share=0.6, chat_daily_usd=5.0)
    assert await guard(FixedSpend(chat=4.0, today=4.0), policy).headroom("chat") == pytest.approx(
        1.0
    )
    with pytest.raises(BudgetExceeded):
        await guard(FixedSpend(chat=5.0, today=5.0), policy).check("chat")


async def test_headroom_is_the_smallest_room_under_any_cap() -> None:
    assert await guard(FixedSpend(chat=10.0, today=0.5)).headroom("chat") == pytest.approx(
        40.0 * 0.4 / 15 - 0.5
    )


async def test_a_zero_budget_stops_every_call() -> None:
    for purpose in ("chat", "extraction"):
        with pytest.raises(BudgetExceeded):
            await guard(FixedSpend(), BudgetPolicy(0.0)).check(purpose)  # type: ignore[arg-type]


async def test_spend_is_cached_for_the_ttl_then_read_again() -> None:
    spend = FixedSpend(chat=1.0)
    clock = [100.0]
    cached = BudgetGuard(
        spend, BudgetPolicy(40.0), lambda: NOW, ttl_s=5.0, monotonic=lambda: clock[0]
    )
    await cached.check("chat")
    spend.month["chat"] = 16.0
    clock[0] = 104.9
    await cached.check("chat")
    assert len(spend.windows) == 1

    clock[0] = 105.0
    with pytest.raises(BudgetExceeded):
        await cached.check("chat")
    assert len(spend.windows) == 2


async def test_new_month_is_not_served_from_the_cache() -> None:
    spend = FixedSpend(chat=16.0)
    today = [NOW]
    cached = BudgetGuard(spend, BudgetPolicy(40.0), lambda: today[0], monotonic=lambda: 0.0)
    with pytest.raises(BudgetExceeded):
        await cached.check("chat")
    spend.month["chat"] = 0.0
    today[0] = datetime(2026, 12, 1, tzinfo=UTC)
    await cached.check("chat")
    assert spend.windows[-1][0] == datetime(2026, 12, 1, tzinfo=UTC)


async def test_new_day_is_not_served_from_the_cache() -> None:
    spend = FixedSpend(chat=2.0, today=2.0)
    today = [NOW]
    cached = BudgetGuard(spend, BudgetPolicy(40.0), lambda: today[0], monotonic=lambda: 0.0)
    with pytest.raises(BudgetExceeded):
        await cached.check("chat")
    spend.today["chat"] = 0.0
    today[0] = datetime(2026, 11, 27, 0, 1, tzinfo=UTC)
    await cached.check("chat")
    assert spend.windows[-1][1] == datetime(2026, 11, 27, tzinfo=UTC)


def test_the_process_guard_takes_its_caps_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from jobmatcher.budget import guard as guard_module
    from jobmatcher.config import Settings

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_monthly_budget_usd=30.0,
        llm_extraction_budget_share=0.2,
        llm_chat_daily_budget_usd=3.0,
    )
    monkeypatch.setattr(guard_module, "get_settings", lambda: settings)
    guard_module.get_budget_guard.cache_clear()
    try:
        policy = guard_module.get_budget_guard().policy
    finally:
        guard_module.get_budget_guard.cache_clear()
    assert policy == BudgetPolicy(30.0, 0.2, 3.0, 2.0)


def test_llm_clients_share_one_guard_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    from jobmatcher import llm
    from jobmatcher.budget.guard import get_budget_guard
    from jobmatcher.config import Settings

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    first, second = llm.get_llm("extraction"), llm.get_llm("chat")
    assert isinstance(first, llm.OpenAICompatClient)
    assert isinstance(second, llm.OpenAICompatClient)
    assert first.guard is second.guard is get_budget_guard()
