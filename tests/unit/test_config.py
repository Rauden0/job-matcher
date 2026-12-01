import pytest
from pydantic import ValidationError

from jobmatcher.config import Settings


def make(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_defaults_are_valid_and_hide_secrets() -> None:
    settings = make(llm_api_key="sk-secret")
    assert settings.llm_provider == "openai_compat"
    assert "sk-secret" not in repr(settings)
    assert settings.llm_api_key.get_secret_value() == "sk-secret"


@pytest.mark.parametrize(
    "overrides",
    [
        {"llm_provider": "openai"},
        {"database_url": "postgresql://x@y/z"},
        {"amqp_url": "http://rabbit"},
        {"llm_extraction_budget_share": 1.5},
        {"chat_requests_per_minute": 0},
        {"embedding_dim": 1024},
        {"extraction_mode": "batch"},
        {"log_format": "xml"},
        {"otel_exporter_otlp_endpoint": "phoenix:6006"},
        {"otel_service_name": ""},
        {"otel_capture_content": "sometimes"},
        {"llm_base_url": "localhost:11434/v1"},
        {"llm_base_url": ""},
        {"chat_llm_base_url": "ftp://groq"},
        {"llm_provider": "anthropic", "chat_llm_provider": "openai_compat"},
        {
            "llm_provider": "anthropic",
            "chat_llm_provider": "openai_compat",
            "chat_llm_model": "openai/gpt-oss-120b",
        },
        {"chat_llm_provider": "anthropic"},
        {"llm_provider": "anthropic", "chat_llm_base_url": "https://api.groq.com/openai/v1"},
        {"oidc_issuer": "http://idp.example.com", "auth_insecure_dev": False},
        {"turnstile_secret": "secret"},
        {"turnstile_site_key": "site-key"},
        {"chat_max_streams": 41},
        {"db_pool_size": 4, "db_max_overflow": 4, "chat_max_streams": 9},
        {"llm_provider": "anthropic", "llm_effort": "max"},
        {"chat_llm_effort": "extreme"},
    ],
)
def test_invalid_settings_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make(**overrides)


def test_invalid_dsn_is_not_quoted_in_the_error() -> None:
    with pytest.raises(ValidationError) as raised:
        make(database_url="postgresql://jobmatcher:hunter2@db/jobmatcher")
    assert "hunter2" not in str(raised.value)


def test_batch_extraction_with_anthropic_is_valid() -> None:
    assert make(extraction_mode="batch", llm_provider="anthropic").extraction_mode == "batch"


def test_chat_effort_defaults_to_the_extraction_effort_and_may_go_to_max() -> None:
    assert make(llm_provider="anthropic", llm_effort="medium").chat_effort() == "medium"
    settings = make(llm_provider="anthropic", chat_llm_effort="max")
    assert (settings.llm_effort, settings.chat_effort()) == ("low", "max")


def test_tracing_is_off_and_without_content_by_default() -> None:
    settings = make()
    assert settings.otel_exporter_otlp_endpoint == ""
    assert settings.otel_capture_content is False


def test_otlp_endpoint_accepts_http_urls() -> None:
    endpoint = make(otel_exporter_otlp_endpoint="http://phoenix:6006").otel_exporter_otlp_endpoint
    assert endpoint == "http://phoenix:6006"


def test_chat_on_another_provider_with_explicit_values_is_valid() -> None:
    settings = make(
        llm_provider="anthropic",
        chat_llm_provider="openai_compat",
        chat_llm_base_url="https://api.groq.com/openai/v1",
        chat_llm_model="openai/gpt-oss-120b",
    )
    assert settings.chat_llm_provider == "openai_compat"


def test_plain_http_issuer_is_allowed_in_insecure_dev() -> None:
    assert make(oidc_issuer="http://localhost:8080", auth_insecure_dev=True).oidc_issuer


def test_turnstile_with_both_keys_is_valid() -> None:
    assert make(turnstile_secret="secret", turnstile_site_key="site-key").turnstile_site_key
