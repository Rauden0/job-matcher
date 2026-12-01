import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

PER_TOKEN = 1 / 1_000_000


@dataclass(frozen=True, slots=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )


class _ModelPrice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_usd_per_mtok: float = Field(ge=0)
    output_usd_per_mtok: float = Field(ge=0)


class _PriceFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cache_read_factor: float = Field(gt=0)
    cache_write_factor: float = Field(gt=0)
    batch_factor: float = Field(gt=0)
    models: dict[str, _ModelPrice] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class PriceTable:
    prices: dict[str, Price]
    cache_read_factor: float
    cache_write_factor: float
    batch_factor: float

    def price_of(self, model: str) -> Price | None:
        """The listed price, also for a dated or suffixed alias (`claude-haiku-5-5-20261101`)."""
        if model in self.prices:
            return self.prices[model]
        listed = [name for name in self.prices if model.startswith(f"{name}-")]
        return self.prices[max(listed, key=len)] if listed else None

    def cost_usd(self, model: str, usage: TokenUsage, batch: bool = False) -> float:
        price = self.price_of(model)
        if price is None:
            return 0.0
        input_cost = price.input_per_mtok * (
            usage.input_tokens
            + usage.cache_read_tokens * self.cache_read_factor
            + usage.cache_write_tokens * self.cache_write_factor
        )
        total = (input_cost + price.output_per_mtok * usage.output_tokens) * PER_TOKEN
        return total * self.batch_factor if batch else total

    def missing(self, models: list[str]) -> list[str]:
        return sorted({model for model in models if self.price_of(model) is None})


@lru_cache
def load_price_table(path: Path) -> PriceTable:
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        parsed = _PriceFile.model_validate(raw)
    except OSError as exc:
        raise ValueError(f"LLM_PRICES_FILE {path} cannot be read: {exc.strerror}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"LLM_PRICES_FILE {path} is not valid TOML: {exc}") from exc
    except ValidationError as exc:
        raise ValueError(f"LLM_PRICES_FILE {path} is invalid: {_describe(exc)}") from exc
    return PriceTable(
        prices={
            name: Price(model.input_usd_per_mtok, model.output_usd_per_mtok)
            for name, model in parsed.models.items()
        },
        cache_read_factor=parsed.cache_read_factor,
        cache_write_factor=parsed.cache_write_factor,
        batch_factor=parsed.batch_factor,
    )


def _describe(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())


def get_price_table() -> PriceTable:
    # config imports telemetry, which imports this module, so config is resolved at call time.
    from jobmatcher.config import get_settings

    return get_settings().price_table()


def cost_usd(model: str, usage: TokenUsage, batch: bool = False) -> float:
    return get_price_table().cost_usd(model, usage, batch)
