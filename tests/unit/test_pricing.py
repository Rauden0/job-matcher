from pathlib import Path

import pytest

from jobmatcher.budget.pricing import TokenUsage, cost_usd, load_price_table
from jobmatcher.config import DEFAULT_PRICES_FILE, Settings
from jobmatcher.errors import ModelUnpriced
from jobmatcher.llm import chat_target, require_priced_models

PRICES = """
cache_read_factor = 0.5
cache_write_factor = 2.0
batch_factor = 0.25

[models."m-small"]
input_usd_per_mtok = 1.0
output_usd_per_mtok = 4.0
"""


def prices_file(tmp_path: Path, text: str = PRICES) -> Path:
    path = tmp_path / "prices.toml"
    path.write_text(text, encoding="utf-8")
    return path


def anthropic(path: Path, **fields: str) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None, llm_provider="anthropic", llm_api_key="k", llm_prices_file=path, **fields
    )


def test_haiku_cost_counts_cache_and_output() -> None:
    usage = TokenUsage(1_000_000, 1_000_000, cache_read_tokens=1_000_000, cache_write_tokens=0)
    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(0.10 + 0.50 + 0.01)


def test_batch_halves_cost() -> None:
    usage = TokenUsage(2000, 200)
    assert cost_usd("claude-haiku-5-5", usage, batch=True) == pytest.approx(
        cost_usd("claude-haiku-5-5", usage) / 2
    )


def test_local_models_are_free() -> None:
    assert cost_usd("qwen2.5:7b", TokenUsage(10_000, 10_000)) == 0.0


def test_prompt_tokens_include_cached_ones() -> None:
    assert TokenUsage(1, 2, 3, 4).prompt_tokens == 8


def test_dated_alias_is_priced_like_its_model() -> None:
    usage = TokenUsage(1_000_000, 1_000_000)
    assert cost_usd("claude-haiku-5-5-20261101", usage) == cost_usd("claude-haiku-5-5", usage)
    assert cost_usd("claude-haiku-5-50", usage) == 0.0


def test_hosted_open_models_are_priced() -> None:
    usage = TokenUsage(1_000_000, 1_000_000)
    assert cost_usd("openai/gpt-oss-120b", usage) == pytest.approx(0.15 + 0.60)


def test_the_shipped_price_file_is_valid_and_priced_the_same_as_before() -> None:
    table = load_price_table(DEFAULT_PRICES_FILE)
    assert (table.cache_read_factor, table.cache_write_factor, table.batch_factor) == (
        0.1,
        1.25,
        0.5,
    )
    assert len(table.prices) == 9
    assert table.price_of("claude-sonnet-5-5-20261101") == table.prices["claude-sonnet-5-5"]


def test_a_price_file_sets_the_prices_and_the_factors(tmp_path: Path) -> None:
    table = load_price_table(prices_file(tmp_path))
    usage = TokenUsage(1_000_000, 1_000_000, cache_read_tokens=1_000_000, cache_write_tokens=1)
    assert table.cost_usd("m-small-20261101", usage) == pytest.approx(1.0 + 4.0 + 0.5 + 2e-6)
    assert table.cost_usd("m-small", usage, batch=True) == pytest.approx(0.25 * (5.5 + 2e-6))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not toml [", "not valid TOML"),
        (PRICES.replace("batch_factor = 0.25\n", ""), "batch_factor"),
        (PRICES.replace("1.0\noutput", "-1.0\noutput"), "input_usd_per_mtok"),
        (PRICES.replace("4.0", '"cheap"'), "output_usd_per_mtok"),
        (PRICES + "surprise = 1\n", "surprise"),
        (PRICES.split("[models")[0], "models"),
    ],
)
def test_an_invalid_price_file_stops_settings(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        anthropic(prices_file(tmp_path, text))


def test_a_missing_price_file_stops_settings(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot be read"):
        anthropic(tmp_path / "absent.toml", llm_model="m-small")


def test_the_price_file_comes_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PRICES_FILE", str(prices_file(tmp_path)))
    assert Settings(_env_file=None).llm_prices_file == tmp_path / "prices.toml"  # type: ignore[call-arg]


def test_every_configured_model_priced_passes(tmp_path: Path) -> None:
    require_priced_models(anthropic(prices_file(tmp_path), llm_model="m-small"))


def test_an_unpriced_extraction_model_stops_startup(tmp_path: Path) -> None:
    with pytest.raises(ModelUnpriced, match="claude-haiku-9"):
        require_priced_models(anthropic(prices_file(tmp_path), llm_model="claude-haiku-9"))


def test_an_unpriced_chat_model_stops_startup(tmp_path: Path) -> None:
    settings = anthropic(prices_file(tmp_path), llm_model="m-small", chat_llm_model="m-large")
    assert chat_target(settings)[3] == "m-large"
    with pytest.raises(ModelUnpriced, match="m-large"):
        require_priced_models(settings)


def test_the_batch_model_is_the_extraction_model(tmp_path: Path) -> None:
    settings = anthropic(prices_file(tmp_path), llm_model="m-large", extraction_mode="batch")
    with pytest.raises(ModelUnpriced, match="m-large"):
        require_priced_models(settings)


def test_a_dated_alias_of_a_priced_model_passes(tmp_path: Path) -> None:
    require_priced_models(anthropic(prices_file(tmp_path), llm_model="m-small-20261101"))


def test_a_local_ollama_model_needs_no_price(tmp_path: Path) -> None:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, llm_prices_file=prices_file(tmp_path), llm_model="qwen2.5:7b"
    )
    require_priced_models(settings)


def test_the_docker_image_ships_the_price_file() -> None:
    root = DEFAULT_PRICES_FILE.parents[1]
    assert "COPY config ./config" in (root / "Dockerfile").read_text(encoding="utf-8")
    assert not (root / ".dockerignore").read_text(encoding="utf-8").count("config")
