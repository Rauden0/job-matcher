import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fakes import StallingSdk
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.budget.guard import BudgetGuard, BudgetPolicy
from jobmatcher.budget.ledger import UsageLedger
from jobmatcher.budget.limits import ClientLimiter
from jobmatcher.budget.pricing import TokenUsage
from jobmatcher.errors import BudgetExceeded, RateLimited
from jobmatcher.llm import AnthropicClient, OpenAICompatClient


async def test_ledger_sums_cost_and_client_tokens(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    async with sessionmaker() as session, session.begin():
        await session.execute(text("TRUNCATE llm_usage"))
    ledger = UsageLedger(sessionmaker)
    usage = TokenUsage(10_000, 1_000)
    await ledger.record(purpose="chat", model="claude-haiku-5-5", usage=usage, client_id="a")
    await ledger.record(purpose="extraction", model="claude-haiku-5-5", usage=usage, batch=True)

    since = datetime.now(UTC) - timedelta(minutes=1)
    spend = await ledger.spend(since, since)
    assert round(spend.month["chat"], 6) == round(spend.today["chat"], 6) == 0.0015
    assert round(spend.total, 6) == round(0.0015 + 0.00075, 6)
    assert await ledger.client_tokens_since("a", since) == 11_000
    assert await ledger.client_tokens_since("b", since) == 0


async def test_ledger_splits_spend_by_purpose_into_the_month_and_the_day(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    ledger = UsageLedger(sessionmaker)
    usage = TokenUsage(10_000, 1_000)
    await ledger.record(purpose="chat", model="claude-haiku-5-5", usage=usage, client_id="a")
    await ledger.record(purpose="extraction", model="claude-haiku-5-5", usage=usage)
    async with sessionmaker() as session, session.begin():
        await session.execute(text("UPDATE llm_usage SET created_at = now() - interval '3 hours'"))
    await ledger.record(purpose="chat", model="claude-haiku-5-5", usage=usage, client_id="a")

    now = datetime.now(UTC)
    spend = await ledger.spend(now - timedelta(days=1), now - timedelta(hours=1))
    assert round(spend.month["chat"], 6) == 0.003
    assert round(spend.today["chat"], 6) == 0.0015
    assert round(spend.month["extraction"], 6) == 0.0015
    assert spend.today["extraction"] == 0.0


async def test_cancelled_chat_call_counts_against_the_budget_and_the_client(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    ledger, sdk = UsageLedger(sessionmaker), StallingSdk()
    llm = AnthropicClient(
        "key", "claude-haiku-5-5", purpose="chat", client_id="a", ledger=ledger, sdk=sdk
    )
    messages = [{"role": "user", "content": "python?"}]
    call = asyncio.create_task(llm.create_message(system="s", messages=messages, tools=[]))
    await sdk.waiting.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    since = datetime.now(UTC) - timedelta(minutes=1)
    assert (await ledger.spend(since, since)).total > 0
    assert await ledger.client_tokens_since("a", since) > 4096  # max_tokens and the prompt
    limiter = ClientLimiter(ledger, requests_per_minute=10, daily_tokens=4096)
    with pytest.raises(RateLimited):
        await limiter.check_tokens(await limiter.count("a"))


async def test_rejected_attempt_counts_against_the_budget_and_the_client(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    rejected = {"error": {"code": "tool_use_failed", "failed_generation": "g" * 3000}}
    answer = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }
    responses = [httpx.Response(400, json=rejected), httpx.Response(200, json=answer)]
    groq, ledger = "https://api.groq.com/openai/v1", UsageLedger(sessionmaker)
    transport = httpx.MockTransport(lambda _: responses.pop(0))
    llm = OpenAICompatClient(
        groq,
        "openai/gpt-oss-120b",
        purpose="chat",
        client_id="a",
        ledger=ledger,
        http=httpx.AsyncClient(base_url=groq, transport=transport),
        estimate_chars_per_token=3.0,
    )
    messages = [{"role": "user", "content": "python?"}]
    await llm.create_message(system="s", messages=messages, tools=[])

    async with sessionmaker() as session:
        query = text("SELECT estimated, output_tokens FROM llm_usage ORDER BY id")
        rows = [tuple(row) for row in await session.execute(query)]
    assert rows == [(True, 1000), (False, 10)]
    since = datetime.now(UTC) - timedelta(minutes=1)
    assert await ledger.client_tokens_since("a", since) > 1000 + 110
    # The answer alone (about $0.00002) stays under chat's $0.0004; with the estimate it does not.
    guard = BudgetGuard(ledger, BudgetPolicy(monthly_usd=0.001), ttl_s=0)
    with pytest.raises(BudgetExceeded):
        await guard.check("chat")
