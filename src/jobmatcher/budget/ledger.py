from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobmatcher.budget.pricing import TokenUsage, cost_usd
from jobmatcher.db.models import LlmUsage
from jobmatcher.db.session import get_sessionmaker


def month_start(now: datetime) -> datetime:
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def day_start(now: datetime) -> datetime:
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


@dataclass(frozen=True, slots=True)
class Spend:
    """USD spent per purpose since the month started and since the day started."""

    month: Mapping[str, float]
    today: Mapping[str, float]

    @property
    def total(self) -> float:
        return sum(self.month.values())


class UsageLedger:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self.sessionmaker = sessionmaker

    async def record(
        self,
        *,
        purpose: str,
        model: str,
        usage: TokenUsage,
        client_id: str | None = None,
        batch: bool = False,
        estimated: bool = False,
    ) -> float:
        cost = cost_usd(model, usage, batch)
        async with self.sessionmaker() as session, session.begin():
            session.add(
                LlmUsage(
                    purpose=purpose,
                    client_id=client_id,
                    model=model,
                    batch=batch,
                    estimated=estimated,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_tokens,
                    cache_write_tokens=usage.cache_write_tokens,
                    cost_usd=cost,
                )
            )
        return cost

    async def spend(self, month: datetime, day: datetime) -> Spend:
        """Per purpose, since `month` and since `day` (which is not before `month`)."""
        cost = func.sum(LlmUsage.cost_usd)
        query = (
            select(LlmUsage.purpose, cost, cost.filter(LlmUsage.created_at >= day))
            .where(LlmUsage.created_at >= month)
            .group_by(LlmUsage.purpose)
        )
        async with self.sessionmaker() as session:
            rows = (await session.execute(query)).all()
        return Spend(
            month={purpose: float(spent) for purpose, spent, _ in rows},
            today={purpose: float(today or 0) for purpose, _, today in rows},
        )

    async def average_cost(self, purpose: str, *, batch: bool, since: datetime) -> float | None:
        query = select(func.avg(LlmUsage.cost_usd)).where(
            LlmUsage.purpose == purpose, LlmUsage.batch == batch, LlmUsage.created_at >= since
        )
        async with self.sessionmaker() as session:
            average = (await session.execute(query)).scalar_one()
        return None if average is None else float(average)

    async def client_tokens_since(self, client_id: str, since: datetime) -> int:
        tokens = (
            LlmUsage.input_tokens
            + LlmUsage.output_tokens
            + LlmUsage.cache_read_tokens
            + LlmUsage.cache_write_tokens
        )
        query = select(func.coalesce(func.sum(tokens), 0)).where(
            LlmUsage.client_id == client_id, LlmUsage.created_at >= since
        )
        async with self.sessionmaker() as session:
            return int((await session.execute(query)).scalar_one())


def utc_now() -> datetime:
    return datetime.now(UTC)


@lru_cache
def get_usage_ledger() -> UsageLedger:
    return UsageLedger(get_sessionmaker())
