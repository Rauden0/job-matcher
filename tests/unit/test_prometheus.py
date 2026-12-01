from datetime import UTC, datetime, timedelta, tzinfo
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client import REGISTRY

from jobmatcher import metrics, telemetry
from jobmatcher.budget.pricing import TokenUsage
from jobmatcher.errors import BudgetExceeded
from jobmatcher.ingest.batch_extract import BatchExtraction, InFlight
from jobmatcher.search.embeddings import HashingEmbedder


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_llm_call_records_calls_tokens_and_cost() -> None:
    labels = {"purpose": "chat", "model": "claude-haiku-5-5"}
    calls = sample("jobmatcher_llm_calls_total", **labels, provider="anthropic", outcome="ok")
    tokens_in = sample("jobmatcher_llm_tokens_total", **labels, kind="input")
    cost = sample("jobmatcher_llm_cost_usd_total", **labels)

    with telemetry.llm_call("anthropic", "claude-haiku-5-5", purpose="chat") as span:
        usage = TokenUsage(input_tokens=1000, output_tokens=200)
        span.response(usage, model=None, response_id=None, finish_reason=None, output=[])

    ok = sample("jobmatcher_llm_calls_total", **labels, provider="anthropic", outcome="ok")
    assert ok == calls + 1
    assert sample("jobmatcher_llm_tokens_total", **labels, kind="input") == tokens_in + 1000
    assert sample("jobmatcher_llm_cost_usd_total", **labels) == pytest.approx(cost + 0.0002)
    assert sample("jobmatcher_llm_call_duration_seconds_count", **labels) >= 1


async def test_batch_result_counts_its_cost_at_the_batch_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Ledger:
        async def record(self, **_: Any) -> None:
            return None

    async def fail(*_: Any) -> None:
        return None

    labels = {"purpose": "extraction", "model": "claude-haiku-5-5"}
    before = sample("jobmatcher_llm_cost_usd_total", **labels)
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200)
    result = SimpleNamespace(
        custom_id="job-1",
        result=SimpleNamespace(type="succeeded", message=SimpleNamespace(usage=usage, content=[])),
    )
    batch = BatchExtraction(
        None,
        None,  # type: ignore[arg-type]
        Ledger(),  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        "claude-haiku-5-5",
        poll_interval_s=60.0,
        max_poll_failures=30,
        embedder=HashingEmbedder(8),
    )
    monkeypatch.setattr(batch, "fail", fail)

    await batch.apply_one(InFlight("b", "claude-haiku-5-5", {1: b"hash"}), result)

    assert sample("jobmatcher_llm_cost_usd_total", **labels) == pytest.approx(before + 0.0001)


def test_llm_call_refused_by_budget_counts_as_budget_exceeded() -> None:
    labels = {"purpose": "chat", "model": "m", "provider": "ollama"}
    before = sample("jobmatcher_llm_calls_total", **labels, outcome="budget_exceeded")
    with (
        pytest.raises(BudgetExceeded),
        telemetry.llm_call("ollama", "m", purpose="chat"),
    ):
        raise BudgetExceeded("chat", 5.0, 5.0)
    after = sample("jobmatcher_llm_calls_total", **labels, outcome="budget_exceeded")
    assert after == before + 1


def test_llm_call_without_a_response_counts_as_error() -> None:
    labels = {"purpose": "extraction", "model": "m", "provider": "ollama", "outcome": "error"}
    before = sample("jobmatcher_llm_calls_total", **labels)
    with telemetry.llm_call("ollama", "m", purpose="extraction"):
        pass
    assert sample("jobmatcher_llm_calls_total", **labels) == before + 1


def test_end_chat_counts_the_outcome() -> None:
    before = sample("jobmatcher_chat_turns_total", outcome="answer")
    span = telemetry.start_chat(request_id=None, has_cv=False, history_turns=0)
    telemetry.end_chat(span, outcome="answer", llm_calls=1, tool_calls=0)
    assert sample("jobmatcher_chat_turns_total", outcome="answer") == before + 1


def test_outbox_lag_is_the_age_of_the_oldest_row() -> None:
    metrics.recorder.outbox_oldest(datetime.now(UTC) - timedelta(seconds=90))
    assert 89 < sample("jobmatcher_outbox_lag_seconds") < 100
    metrics.recorder.outbox_oldest(None)
    assert sample("jobmatcher_outbox_lag_seconds") == 0


def test_outbox_lag_keeps_growing_until_the_relay_looks_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = datetime.now(UTC)
    metrics.recorder.outbox_oldest(seen - timedelta(seconds=90))

    class TenMinutesLater(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> "TenMinutesLater":
            later = seen + timedelta(minutes=10)
            return cls.fromtimestamp(later.timestamp(), tz)

    monkeypatch.setattr(metrics, "datetime", TenMinutesLater)
    assert 689 < sample("jobmatcher_outbox_lag_seconds") < 700
    metrics.recorder.outbox_oldest(None)


def test_outbox_published_counts_rows() -> None:
    before = sample("jobmatcher_outbox_published_total")
    metrics.recorder.outbox_published(3)
    assert sample("jobmatcher_outbox_published_total") == before + 3


def instrumented_app() -> FastAPI:
    app = FastAPI()

    @app.get("/items/{item_id}")
    async def item(item_id: int) -> dict[str, int]:
        return {"id": item_id}

    metrics.instrument(app)
    return app


async def test_middleware_labels_requests_by_route_template() -> None:
    labels = {"method": "GET", "route": "/items/{item_id}", "status": "200"}
    before = sample("jobmatcher_http_request_duration_seconds_count", **labels)
    unmatched = {"method": "GET", "route": metrics.UNMATCHED_ROUTE, "status": "404"}
    before_unmatched = sample("jobmatcher_http_request_duration_seconds_count", **unmatched)
    transport = httpx.ASGITransport(app=instrumented_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        await client.get("/items/1")
        await client.get("/items/2")
        await client.get("/nope/3")
    assert sample("jobmatcher_http_request_duration_seconds_count", **labels) == before + 2
    after_unmatched = sample("jobmatcher_http_request_duration_seconds_count", **unmatched)
    assert after_unmatched == before_unmatched + 1
    first_byte = {"method": "GET", "route": "/items/{item_id}"}
    assert sample("jobmatcher_http_first_byte_seconds_count", **first_byte) >= 2


async def test_unknown_methods_share_one_label() -> None:
    labels = {"method": metrics.OTHER_METHOD, "route": metrics.UNMATCHED_ROUTE}
    before = sample("jobmatcher_http_first_byte_seconds_count", **labels)
    transport = httpx.ASGITransport(app=instrumented_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        await client.request("BREW", "/nope")
        await client.request("PROPFIND", "/nope")
    assert sample("jobmatcher_http_first_byte_seconds_count", **labels) == before + 2


async def test_metrics_endpoint_serves_loopback_but_not_through_a_proxy() -> None:
    transport = httpx.ASGITransport(app=instrumented_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        direct = await client.get("/metrics")
        proxied = await client.get("/metrics", headers={"X-Forwarded-For": "203.0.113.9"})
    assert direct.status_code == 200
    assert "jobmatcher_llm_calls_total" in direct.text
    assert proxied.status_code == 404


async def test_metrics_endpoint_needs_the_token_from_another_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobmatcher.config import Settings

    token = "scrape-token" * 3
    settings = Settings(_env_file=None, metrics_token=token)  # type: ignore[call-arg]
    monkeypatch.setattr(metrics.config, "get_settings", lambda: settings)
    transport = httpx.ASGITransport(app=instrumented_app(), client=("10.0.0.5", 4000))
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        anonymous = await client.get("/metrics")
        wrong = await client.get("/metrics", headers={"Authorization": "Bearer nope"})
        scraper = await client.get("/metrics", headers={"Authorization": f"Bearer {token}"})
    assert (anonymous.status_code, wrong.status_code, scraper.status_code) == (404, 404, 200)


@pytest.mark.parametrize(("token", "accepted"), [("", True), ("m" * 32, True), ("m" * 31, False)])
def test_a_set_metrics_token_needs_32_characters(token: str, accepted: bool) -> None:
    from jobmatcher.config import Settings

    if accepted:
        Settings(_env_file=None, metrics_token=token)  # type: ignore[call-arg]
        return
    with pytest.raises(ValueError, match="METRICS_TOKEN"):
        Settings(_env_file=None, metrics_token=token)  # type: ignore[call-arg]


def test_metrics_port_comes_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from jobmatcher.config import Settings

    served: list[int] = []
    settings = Settings(_env_file=None, metrics_port=9100)  # type: ignore[call-arg]
    monkeypatch.setattr(metrics.config, "get_settings", lambda: settings)
    monkeypatch.setattr(metrics.recorder, "serve", served.append)
    metrics.serve_from_env()
    assert served == [9100]


def test_without_prometheus_client_nothing_is_mounted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics, "recorder", metrics.Recorder())
    app = FastAPI()
    metrics.instrument(app)
    metrics.serve_from_env()
    metrics.recorder.chat_turn("answer")
    assert all(getattr(r, "path", None) != metrics.PATH for r in app.routes)


def test_cache_lookups_and_rejections_are_counted() -> None:
    labels = {"cache": "query_embedding", "result": "hit"}
    hits = sample("jobmatcher_cache_lookups_total", **labels)
    rejected = sample("jobmatcher_rejected_requests_total", reason="rate_limit_cv")
    metrics.recorder.cache_lookup("query_embedding", True)
    metrics.recorder.rejected("rate_limit_cv")
    assert sample("jobmatcher_cache_lookups_total", **labels) == hits + 1
    assert sample("jobmatcher_rejected_requests_total", reason="rate_limit_cv") == rejected + 1


def test_llm_tokens_break_out_cache_reads_and_writes() -> None:
    labels = {"purpose": "chat", "model": "claude-haiku-5-5"}
    before = {
        kind: sample("jobmatcher_llm_tokens_total", **labels, kind=kind)
        for kind in ("input", "cache_read", "cache_write")
    }
    with telemetry.llm_call("anthropic", "claude-haiku-5-5", purpose="chat") as span:
        usage = TokenUsage(
            input_tokens=100, output_tokens=20, cache_read_tokens=700, cache_write_tokens=50
        )
        span.response(usage, model=None, response_id=None, finish_reason=None, output=[])
    after = {
        kind: sample("jobmatcher_llm_tokens_total", **labels, kind=kind) - before[kind]
        for kind in before
    }
    assert after == {"input": 850, "cache_read": 700, "cache_write": 50}


def test_stale_cache_lookups_and_cache_sizes_are_reported() -> None:
    stale = sample("jobmatcher_cache_lookups_total", cache="chat_answer", result="stale")
    metrics.recorder.cache_lookup("chat_answer", False, stale=True)
    assert sample("jobmatcher_cache_lookups_total", cache="chat_answer", result="stale") == (
        stale + 1
    )
    entries = [3]
    metrics.recorder.cache_size("test_cache", lambda: entries[0], lambda: 1024)
    entries[0] = 5
    assert sample("jobmatcher_cache_entries", cache="test_cache") == 5
    assert sample("jobmatcher_cache_bytes", cache="test_cache") == 1024
