from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, PositiveFloat, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from jobmatcher import telemetry
from jobmatcher.budget.pricing import PriceTable, load_price_table
from jobmatcher.db.models import EMBEDDING_DIM
from jobmatcher.errors import retry_delay_s
from jobmatcher.logs import LogFormat

Provider = Literal["anthropic", "openai_compat"]
Effort = Literal["low", "medium", "high", "max"]
# Extraction turns thinking off, which Claude Haiku 5.5 accepts only at effort high or below.
EXTRACTION_EFFORTS: tuple[Effort, ...] = ("low", "medium", "high")
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
AuthMode = Literal["session", "oidc"]

MIN_METRICS_TOKEN_CHARS = 32
DEFAULT_PRICES_FILE = Path(__file__).parents[2] / "config" / "llm_prices.toml"


class Settings(BaseSettings):
    # Validation errors would otherwise quote DATABASE_URL and AMQP_URL with their passwords.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    database_url: str = Field(
        default="postgresql+asyncpg://jobmatcher:jobmatcher@localhost:5432/jobmatcher",
        pattern=r"^postgresql\+asyncpg://",
    )
    amqp_url: str = Field(default="amqp://guest:guest@localhost:5672/", pattern=r"^amqps?://")
    # Connections per process: DB_POOL_SIZE kept open, up to DB_MAX_OVERFLOW more under load,
    # and a checkout waits DB_POOL_TIMEOUT_S before failing. Together they must cover
    # CHAT_MAX_STREAMS, so every chat stream can run a tool query at the same time.
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=30, ge=0)
    db_pool_timeout_s: float = Field(default=10.0, gt=0)

    llm_provider: Provider = "openai_compat"
    llm_base_url: str = Field(default="http://localhost:11434/v1", pattern=r"^https?://\S+$")
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = Field(default="qwen2.5:7b", min_length=1)
    # Per attempt; the Anthropic SDK retries a timed-out or failed call LLM_MAX_RETRIES times,
    # so one call can take LLM_TIMEOUT_S * (LLM_MAX_RETRIES + 1).
    llm_timeout_s: float = Field(default=180.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    # Constrain OpenAI-compatible JSON output to the schema (`response_format`). Ollama and
    # most servers support it; turn off for one that rejects the parameter.
    llm_structured_output: bool = True
    # Connecting to the provider; the read timeout is LLM_TIMEOUT_S.
    llm_connect_timeout_s: float = Field(default=5.0, gt=0)
    # A 429 whose Retry-After is longer than this fails the call instead of waiting for it
    # (OpenAI-compatible providers; free tiers have tight per-minute limits).
    llm_max_rate_limit_wait_s: float = Field(default=60.0, ge=0)
    # Samples of one OpenAI-compatible call, counting the retried 429s and Groq's
    # `tool_use_failed` 400s.
    llm_openai_attempts: int = Field(default=5, ge=1, le=20)
    # Per model and million tokens in USD, and the cache and batch factors; see
    # config/llm_prices.toml. Every model in use must be priced, or the services refuse to start.
    llm_prices_file: Path = DEFAULT_PRICES_FILE
    # Sent as `reasoning_effort` to OpenAI-compatible reasoning models (gpt-oss on Groq).
    llm_reasoning_effort: Literal["", "low", "medium", "high"] = ""
    # Optional overrides for the chat agent, which needs stronger tool use than extraction
    # (e.g. extraction on a local model, chat on a hosted one). Empty = same as above; a
    # different CHAT_LLM_PROVIDER inherits nothing, so the other provider's key never leaks.
    chat_llm_provider: Provider | Literal[""] = ""
    chat_llm_base_url: str = Field(default="", pattern=r"^(https?://\S+)?$")
    chat_llm_api_key: SecretStr = SecretStr("")
    chat_llm_model: str = ""
    # Anthropic effort of extraction (postings and CVs), low to high; CHAT_LLM_EFFORT, when set,
    # is the chat agent's, which thinks adaptively and also takes max.
    llm_effort: Effort = "low"
    chat_llm_effort: Effort | Literal[""] = ""
    # 0 stops every LLM call, as an exhausted budget does.
    llm_monthly_budget_usd: float = Field(default=40.0, ge=0)
    # Reserved for extraction (CV extraction included); chat may spend only the rest.
    llm_extraction_budget_share: float = Field(default=0.6, ge=0, le=1)
    # What chat may spend in one UTC day. Unset: twice an even day's share of chat's part.
    llm_chat_daily_budget_usd: float | None = Field(default=None, ge=0)
    extraction_mode: Literal["sync", "batch"] = "sync"
    # LLM extractions of one posting before it keeps its heuristic facts for good.
    extraction_max_attempts: int = Field(default=3, ge=1, le=10)
    # Hours a job waits after its 1st, 2nd, ... failed LLM extraction before the next try; the
    # last delay repeats. A JSON list in the environment: EXTRACTION_RETRY_DELAYS_H=[1,6,24].
    extraction_retry_delays_h: list[PositiveFloat] = Field(default=[1.0, 6.0, 24.0], min_length=1)
    # Spend, in USD, that chat may use in a day without LLM_CHAT_DAILY_BUDGET_USD: this many
    # times an even day's share of chat's part of the month.
    llm_chat_daily_burst: float = Field(default=2.0, gt=0)
    # How long the budget guard reuses the spend it read from the ledger; a cap can overshoot
    # by what is spent in that time.
    budget_spend_cache_ttl_s: float = Field(default=5.0, ge=0)
    # Characters per token of the estimate charged when the provider reports no usage: a
    # cancelled call, or an attempt Groq rejected with tool_use_failed. Text averages about
    # four; fewer makes the estimate err high, as an estimate charged to a budget should.
    llm_estimate_chars_per_token: float = Field(default=3.0, gt=0)
    chat_requests_per_minute: int = Field(default=6, ge=1)
    chat_daily_tokens_per_client: int = Field(default=300_000, ge=1)
    embedding_model: str = "intfloat/multilingual-e5-small"
    # The commit of the model repository; empty takes the pinned one for a model in
    # `search.embeddings.PINNED_REVISIONS`, else the repository's current one.
    embedding_revision: str = ""
    embedding_dim: int = EMBEDDING_DIM

    # Shared secret the repeater sends as X-Ingest-Token, at least 32 characters. The API
    # refuses to start without one unless AUTH_INSECURE_DEV=true, which skips the check.
    ingest_token: SecretStr = SecretStr("")
    # /ingest/* carries whole postings and gzipped listings from a trusted service, so it gets
    # a larger body limit than the public endpoints (MAX_REQUEST_BODY_BYTES).
    ingest_max_body_bytes: int = Field(default=5 * 1024 * 1024, ge=1024)
    # Open jobs no crawl has listed for this long are closed, so partial or abandoned
    # sources do not keep stale postings searchable.
    job_max_unseen_days: int = Field(default=7, ge=1)
    stale_sweep_interval_s: int = Field(default=3600, ge=1)
    # Exponential backoff of the loops that run through database and broker outages:
    # RETRY_BASE_S after the first failure, doubling up to RETRY_CAP_S.
    retry_base_s: float = Field(default=1.0, gt=0)
    retry_cap_s: float = Field(default=60.0, gt=0)

    # Outbox relay: rows published per batch, the wait when the outbox is empty, the broker's
    # confirm timeout per message and the interval of the lag gauge.
    outbox_batch_size: int = Field(default=100, ge=1)
    outbox_idle_sleep_s: float = Field(default=1.0, gt=0)
    outbox_publish_timeout_s: float = Field(default=30.0, gt=0)
    outbox_lag_check_s: float = Field(default=5.0, gt=0)

    # Batch extraction: jobs per batch, the wait between polls of a running batch and the polls
    # that may fail in a row before the batch is given up. `reextract --every` takes
    # REEXTRACT_ROUND_LIMIT jobs per round.
    extraction_batch_limit: int = Field(default=5000, ge=1)
    extraction_batch_poll_s: float = Field(default=60.0, gt=0)
    extraction_batch_max_poll_failures: int = Field(default=30, ge=1)
    reextract_round_limit: int = Field(default=200, ge=1)

    # Chat agent: rounds of tool calls before the final answer, calls run per round (the
    # rest get an error result) and the characters kept of a tool result from earlier rounds.
    agent_max_rounds: int = Field(default=4, ge=1, le=20)
    agent_max_calls_per_round: int = Field(default=3, ge=1, le=20)
    agent_compact_chars: int = Field(default=600, ge=1)
    # The request's earlier turns together may not exceed this many characters.
    chat_history_chars: int = Field(default=24_000, ge=1)
    # A chat stream slot outlives a stream that ended without releasing it by this much.
    chat_slot_grace_s: float = Field(default=30.0, ge=0)
    # Failed bearer or session checks per client address and minute before 429.
    auth_failures_per_minute: int = Field(default=20, ge=1)
    # Seconds a sign-in attempt stays valid, and the timeout of the calls to the provider.
    login_state_ttl_s: int = Field(default=600, ge=1)
    login_http_timeout_s: float = Field(default=10.0, gt=0)
    # /readyz keeps its answer this long; ingest endpoints wait this long for the embedder.
    readiness_cache_s: float = Field(default=5.0, ge=0)
    embedder_wait_s: float = Field(default=1.0, gt=0)
    # In-memory rate limit store: how often it drops expired windows, and how many keys it holds.
    rate_limit_prune_s: float = Field(default=10.0, gt=0)
    rate_limit_max_memory_keys: int = Field(default=50_000, ge=1)

    # Personal data: uploaded CVs are deleted this many days after upload, and the client
    # address on llm_usage rows (only needed for the daily per-client limit) after two days.
    cv_retention_days: int = Field(default=30, ge=1)
    usage_client_retention_days: int = Field(default=2, ge=2)
    # Published outbox rows are kept this long for debugging, then deleted.
    outbox_retention_days: int = Field(default=7, ge=1)
    # Search chunks of a job closed this long are deleted; the posting itself is kept, and is
    # indexed again if the source publishes it once more.
    closed_job_chunk_retention_days: int = Field(default=90, ge=1)

    # session: an anonymous identity in a signed cookie; oidc: a bearer JWT from OIDC_ISSUER.
    auth_mode: AuthMode = "session"
    # HMAC key for the session cookie, at least 32 characters. The API refuses to start
    # without one unless AUTH_INSECURE_DEV=true, which signs with a key made at startup.
    session_secret: SecretStr = SecretStr("")
    auth_insecure_dev: bool = False
    # Browsers keep Secure cookies on http://localhost; turn off only for plain http elsewhere.
    session_cookie_secure: bool = True
    oidc_issuer: str = Field(default="", pattern=r"^(https?://\S+)?$")
    oidc_audience: str = ""
    # In oidc mode, also require a token for /jobs/search and /jobs/{id}.
    auth_protect_search: bool = False
    # Sign-in with Google / GitHub (session mode): a provider is offered when its client id and
    # secret are set. PUBLIC_BASE_URL is the site's origin as browsers see it (no path); the
    # providers redirect to PUBLIC_BASE_URL/api/auth/callback/<provider>.
    public_base_url: str = Field(default="", pattern=r"^(https?://[^/\s?#]+)?$")
    google_client_id: str = ""
    google_client_secret: SecretStr = SecretStr("")
    github_client_id: str = ""
    github_client_secret: SecretStr = SecretStr("")
    # /auth/login and /auth/callback per client address.
    auth_requests_per_minute: int = Field(default=10, ge=1)
    # uvicorn reads this itself: the peers whose X-Forwarded-For it trusts, i.e. job-matcher-web's
    # nginx, which hands on exactly one address, the visitor's. Read here only so that the API
    # refuses `*` unless AUTH_INSECURE_DEV=true.
    forwarded_allow_ips: str = ""
    # Bearer token for `jobmatcher-mcp --http`; required when it binds to a non-loopback host.
    mcp_http_token: SecretStr = SecretStr("")

    log_level: LogLevel = "INFO"
    log_format: LogFormat = "text"

    # OpenTelemetry traces over OTLP/HTTP, e.g. http://phoenix:6006. Empty = no tracing.
    otel_exporter_otlp_endpoint: str = Field(default="", pattern=r"^(https?://\S+)?$")
    otel_service_name: str = Field(default="jobmatcher", min_length=1)
    # Prompts, completions and tool arguments and results on spans: CV and posting text.
    otel_capture_content: bool = False

    # Scrape port for the worker and the outbox relay, which have no HTTP server; 0 = off.
    metrics_port: int = Field(default=0, ge=0, le=65535)
    # The API serves /metrics to a loopback client that did not come through a proxy, or to
    # any client sending this as a bearer token: 32+ characters when set, since wrong guesses
    # are not counted.
    metrics_token: SecretStr = SecretStr("")

    # Sends the uploaded CV text to the extraction LLM once to build its profile.
    cv_llm_extraction: bool = True
    # An upload whose LLM extraction runs longer keeps the heuristic profile. Keep it below the
    # proxy's timeout (job-matcher-web's nginx gives /api/cv 60 s).
    cv_llm_timeout_s: float = Field(default=40.0, gt=0)
    # Characters of the CV text and tokens of the answer in the extraction prompt.
    cv_prompt_chars: int = Field(default=12_000, ge=1)
    cv_extraction_max_tokens: int = Field(default=1024, ge=1)
    # CV file reading, in child processes: the deadline per file, the processes (uploads read at
    # once, more get 503), the memory each may use where the OS has rlimits (Linux) and how long
    # a started process may take to become ready.
    cv_extract_timeout_s: float = Field(default=10.0, gt=0)
    cv_max_concurrent_extractions: int = Field(default=2, ge=1)
    cv_worker_memory_mb: int = Field(default=512, ge=64)
    cv_worker_start_timeout_s: float = Field(default=30.0, gt=0)

    # Query vectors kept in memory per process (LRU); 0 = off.
    query_embedding_cache_size: int = Field(default=2048, ge=0)
    # memory: per-process windows; postgres: the rate_limit table, shared by all replicas.
    rate_limit_backend: Literal["memory", "postgres"] = "memory"
    search_requests_per_minute: int = Field(default=60, ge=1)
    cv_uploads_per_minute: int = Field(default=5, ge=1)
    cv_uploads_per_day: int = Field(default=20, ge=1)
    cv_deletes_per_minute: int = Field(default=10, ge=1)
    # Signed-in accounts are limited per account. Together, the accounts behind one address
    # get at most this many times one client's CV upload, CV delete and chat request rates.
    signed_in_clients_per_address: int = Field(default=10, ge=1)
    # Larger request bodies get 413 before parsing; a 50k-character CV fits.
    max_request_body_bytes: int = Field(default=256 * 1024, ge=1024)
    # POST /cv/file takes a PDF, DOCX or text file up to this size; only its text is kept.
    cv_file_max_bytes: int = Field(default=5 * 1024 * 1024, ge=1024)
    # /jobs/search responses per process, also the max-age the response advertises; 0 = off.
    search_cache_ttl_s: int = Field(default=60, ge=0)
    search_cache_size: int = Field(default=256, ge=0)
    # Approximate memory the /jobs/search cache may hold per process; this or the size at 0
    # also turns it off.
    search_cache_max_mb: int = Field(default=32, ge=0)
    # First chat turns (no history) replayed from chat_answer_cache for this long; 0 = off.
    chat_answer_cache_ttl_s: int = Field(default=600, ge=0)
    # Concurrent /chat streams per process and per client; more get 503 / 429.
    chat_max_streams: int = Field(default=32, ge=1)
    chat_max_streams_per_client: int = Field(default=3, ge=1)
    # A chat turn still running after this long ends with an error event.
    chat_stream_timeout_s: float = Field(default=300.0, gt=0)
    # The same message from the same client within this window gets 429; 0 = off.
    chat_duplicate_window_s: float = Field(default=10.0, ge=0)
    # Cloudflare Turnstile on POST /cv: the secret turns verification on, the site key shows
    # the widget on the page and is what GET /auth/captcha publishes to job-matcher-web. Both
    # set or both empty (off).
    turnstile_secret: SecretStr = SecretStr("")
    turnstile_site_key: str = Field(default="", pattern=r"^[\w-]*$")
    # Browsers and proxies may keep GET /auth/captcha this long, so a changed site key reaches
    # open pages within it.
    captcha_max_age_s: int = Field(default=300, ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.embedding_dim != EMBEDDING_DIM:
            raise ValueError(
                f"EMBEDDING_DIM={self.embedding_dim} does not match the vector({EMBEDDING_DIM}) "
                "columns; changing it needs a migration"
            )
        if self.extraction_mode == "batch" and self.llm_provider != "anthropic":
            raise ValueError("EXTRACTION_MODE=batch needs LLM_PROVIDER=anthropic")
        self._check_chat_provider()
        if self.llm_provider == "anthropic" and self.llm_effort not in EXTRACTION_EFFORTS:
            raise ValueError(
                f"LLM_EFFORT={self.llm_effort} is the extraction effort, which must be low, "
                "medium or high; set CHAT_LLM_EFFORT for the chat agent"
            )
        if self.chat_max_streams > self.db_pool_size + self.db_max_overflow:
            raise ValueError(
                "CHAT_MAX_STREAMS exceeds DB_POOL_SIZE + DB_MAX_OVERFLOW; streams would wait "
                "for a database connection"
            )
        if self.auth_mode == "oidc" and not (self.oidc_issuer and self.oidc_audience):
            raise ValueError("AUTH_MODE=oidc needs OIDC_ISSUER and OIDC_AUDIENCE")
        if self.oidc_issuer.startswith("http://") and not self.auth_insecure_dev:
            raise ValueError("OIDC_ISSUER must be https unless AUTH_INSECURE_DEV=true")
        self._check_login()
        if bool(self.turnstile_secret.get_secret_value()) != bool(self.turnstile_site_key):
            raise ValueError("set TURNSTILE_SECRET and TURNSTILE_SITE_KEY together")
        if 0 < len(self.metrics_token.get_secret_value()) < MIN_METRICS_TOKEN_CHARS:
            raise ValueError(f"METRICS_TOKEN needs {MIN_METRICS_TOKEN_CHARS}+ characters")
        self.price_table()
        return self

    def price_table(self) -> PriceTable:
        return load_price_table(self.llm_prices_file)

    def retry_delay_s(self, failures: int) -> float:
        return retry_delay_s(failures, self.retry_base_s, self.retry_cap_s)

    def chat_effort(self) -> Effort:
        return self.chat_llm_effort or self.llm_effort

    def cv_lifetime(self) -> timedelta:
        return timedelta(days=self.cv_retention_days)

    def login_providers(self) -> list[str]:
        """The sign-in providers with both a client id and a secret."""
        pairs = {
            "google": (self.google_client_id, self.google_client_secret),
            "github": (self.github_client_id, self.github_client_secret),
        }
        return [name for name, (cid, secret) in pairs.items() if cid and secret.get_secret_value()]

    def _check_login(self) -> None:
        for name, (cid, secret) in {
            "GOOGLE": (self.google_client_id, self.google_client_secret),
            "GITHUB": (self.github_client_id, self.github_client_secret),
        }.items():
            if bool(cid) != bool(secret.get_secret_value()):
                raise ValueError(f"set {name}_CLIENT_ID and {name}_CLIENT_SECRET together")
        if not self.login_providers():
            return
        if not self.public_base_url:
            raise ValueError("signing in with Google or GitHub needs PUBLIC_BASE_URL")
        if self.public_base_url.startswith("http://") and not self.auth_insecure_dev:
            raise ValueError("PUBLIC_BASE_URL must be https unless AUTH_INSECURE_DEV=true")

    def _check_chat_provider(self) -> None:
        chat_provider = self.chat_llm_provider or self.llm_provider
        if chat_provider == "anthropic" and self.chat_llm_base_url:
            raise ValueError("CHAT_LLM_BASE_URL needs an openai_compat chat provider")
        if self.chat_llm_provider in ("", self.llm_provider):
            return
        if not self.chat_llm_model:
            raise ValueError("a CHAT_LLM_PROVIDER other than LLM_PROVIDER needs CHAT_LLM_MODEL")
        if self.chat_llm_provider == "openai_compat" and not self.chat_llm_base_url:
            raise ValueError("CHAT_LLM_PROVIDER=openai_compat needs CHAT_LLM_BASE_URL")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_tracing() -> None:
    settings = get_settings()
    telemetry.configure_tracing(
        settings.otel_exporter_otlp_endpoint,
        service_name=settings.otel_service_name,
        capture_content=settings.otel_capture_content,
    )
