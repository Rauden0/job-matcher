# Coding guidelines

These rules apply to every change in JobMatcher. When a rule and existing code disagree, the
rule wins and the code gets refactored. They follow job-ingestor's coding rules where the two
codebases work the same way, and say so where they deliberately differ.

## Language and tooling

- Python 3.12+, everything typed. `mypy --strict` passes on `src/` (stricter than JobIngestor).
- ruff for lint (`E F I UP B ASYNC BLE`) and formatting; line length 100.
- No `if TYPE_CHECKING:` blocks. Import what you use.
- English for code, names, docs and commit messages. Prompts and fixtures may be Czech.

## Settings, not constants

- A value an operator could reasonably change per environment (batch sizes, sleeps, poll
  intervals, timeouts, TTLs, retries and backoff, rate limits, size budgets, round limits) is a
  field of `Settings` in `config.py`, with today's value as default, and is documented in
  `.env.example`. It reaches code the way settings already do: a constructor argument or
  `get_settings()` in the factory or at call time, never a module-level constant or an
  import-time read of the environment.
- Module-level constants stay for real invariants: limits mirrored by the DB schema or the
  ingest contract, security floors (`MIN_SECRET_CHARS`, `MIN_TOKEN_CHARS`), file-format and
  parser limits, wire formats, and unit conversions (`PER_TOKEN`, `DAYS_PER_MONTH`).
- LLM prices are data: `config/llm_prices.toml` (`LLM_PRICES_FILE`), validated when the settings
  load. A configured model without a price stops startup (`llm.require_priced_models`).

## Errors (exceptions, not `Result`)

JobMatcher uses exceptions where JobIngestor uses `Result`. The code is a pipeline of
async steps whose failures are handled in a few known places (the HTTP layer, the ingest
endpoints, the agent loop, the background loops), and mixing in `Result` without migrating
everything would give two conventions. So:

- Failures a caller is expected to handle derive from `jobmatcher.errors.JobMatcherError`:
  `NotFound`, `LLMUnavailable`, `LLMError`, `ExtractionError`, `ToolError`, `BudgetExceeded`,
  `ClientLimited`. One class per failure the caller handles differently; carry the data needed
  to act on it (`retry_after_s`, `status_code`). Anything else is a bug.
- Third-party exceptions (httpx, the Anthropic SDK, asyncpg, aio-pika) are converted at the
  boundary that calls them: `llm.py` raises only `LLMError`; health checks and the background
  loops catch `SQLAlchemyError` / `OSError`, the outbox relay also `AMQPException`.
- Catch only what you can recover from. `except Exception` is allowed only at a process
  boundary where the alternative is losing work (`/ingest/postings`, whose 503 makes
  job-ingestor's repeater retry; the agent graph, which must end the stream with an error
  event), with `# noqa: BLE001` and the reason. ruff `BLE` enforces this.
- The HTTP layer maps errors in one place, `api/errors.py`, to
  `{"detail", "code", "request_id"[, "errors"]}`. Routes never build error responses or raise
  `HTTPException` for domain failures.

## Structure

| Module | Contains | May import |
|---|---|---|
| `domain` | `RawPosting` (the `job.discovered` contract), `JobFacts`, `Chunk`, enum literals | pydantic only |
| `errors`, `observability`, `caching`, `untrusted`, `api.methods` | error types, logging / request ids / LLM call records, in-process caches and text keys, prompt-input sanitising, the HTTP methods that change state | stdlib |
| `skills`, `heuristics` | the vocabulary of skill names; job facts read by keywords, without a model | `domain`, stdlib |
| `config`, `telemetry`, `metrics` | settings, spans, Prometheus recorders and `/metrics` | each other, `observability`, `errors`, pydantic; `config` also `db.models` (`EMBEDDING_DIM`), `telemetry` also `budget.pricing` (cost on metrics), `metrics` also starlette / FastAPI; `opentelemetry-api` (the SDK only inside `telemetry.otlp_provider`) |
| `db` | models, session factory, repository functions, cache store | `domain`, `errors`, `config` |
| `llm`, `budget` | provider clients, budget guard, usage ledger, request limits | `db`, `config`, `errors`, `observability`, `telemetry`, `caching` |
| `ingest` | worker, indexer, extraction, normalization, chunking, listing sync, batch | everything below `api` |
| `search`, `cv`, `agent` | retrieval, CV profile and comparison, tools and the LangGraph agent | `db`, `domain`, `errors`, `llm`, `search`, the rows above `db`; `agent` also `cv` and `budget.limits`; `langgraph` only in `agent` |
| `api` | FastAPI app, routes, dependencies, error mapping, middleware | everything |
| `retention` | process deleting CVs, usage client addresses, published outbox rows, chunks of long-closed jobs and expired cache rows past their retention | `db`, `config`, `metrics` |
| `mcp_server` | MCP entry point serving `search_jobs` / `get_job` from `Toolbox` | `agent`, `db`, `search`, `config`, `errors`, `observability` |

- Routes parse input, call one service function and shape the response. No queries, no
  orchestration, no business rules in `api/routes/` (see `cv/service.py`, `agent/session.py`).
- `db`, `search`, `cv` and `agent` never import from `ingest`; shared types live in `domain`
  and shared keyword extraction in `skills` and `heuristics`. import-linter (`.importlinter`,
  `lint-imports` in CI) and `tests/unit/test_layering.py` check this.
- `config`, `telemetry` and `metrics` import one another as modules (`from jobmatcher import
  config`) and resolve attributes at call time, so whichever is imported first, the cycle
  between them never sees a half-initialised module.
- Collaborators come in through constructors or FastAPI dependencies (`api/deps.py`); `get_*`
  factories with `lru_cache` build the production instances. There is no DI container.
- Crawling belongs to JobIngestor. JobMatcher only takes `job.discovered` and
  `source.crawled` bodies through `/ingest/*` from its repeater; change `domain.RawPosting` only together with the producer.

## LLM code

- Every provider call goes through an `LLMClient` from `llm.py`, which checks the budget,
  records usage in `llm_usage`, logs `llm_call` with latency and tokens, opens a
  `chat {model}` span and raises `LLMError`.
- The chat agent is a LangGraph `StateGraph` in `agent/graph.py`.
  Use LangGraph for orchestration only: nodes call
  `LLMClient`, never a LangChain chat model, and keep plain dicts in the state rather than
  LangChain message types. Collaborators go in the run's `context`, events out through the
  stream writer.
- LLM output is untrusted input: validate it with Pydantic, normalise what is harmless
  (currency symbols), and never let one bad field discard the rest.
- A prompt change needs an eval run (`eval/run_extraction.py`, `eval/run_agent.py`) and the
  numbers in `eval/RESULTS.md`.

## Style

- Prefer pure functions and immutable data (`@dataclass(frozen=True, slots=True)`, Pydantic
  models). Classes for stateful collaborators (clients, repositories, the toolbox).
- At most two levels of nesting inside a function; early returns and small helpers.
- A file starts with its imports: no module docstring and no header comment. What a module needs
  explained goes on the function or class it explains.
- Almost no comments. A comment explains a non-obvious external constraint (a provider quirk,
  why a filter keeps NULLs), never what the next line does. No docstrings that repeat the
  signature.

## Logging and tracing

- Every module has `log = get_logger(__name__)` from `jobmatcher.logs`; nobody calls
  `logging.getLogger` outside that module. Configure once per process with
  `logs.configure_logging(level, fmt)` (`LOG_LEVEL`, `LOG_FORMAT=text|json`) and stop it on
  shutdown with `logs.stop_logging()` (`logging_scope` for entrypoints; the API's lifespan and
  `atexit` also do). Output is asynchronous: the root logger only enqueues, one listener thread
  formats and writes, so anything that reads contextvars (the request id) runs in the logging
  thread's `ContextQueueHandler.prepare`. Every line carries the request id when there is one.
- Log events that matter for operations with a stable name and `extra` fields: `llm_call`,
  `chat_turn`, `http_request`. Never log secrets, CV text or full prompts.
- Spans come from the helpers in `telemetry.py` (`llm_call`, `tool_call`, `start_chat`), which
  hold every attribute name; the GenAI conventions are not stable yet. Content goes on a span
  only behind `OTEL_CAPTURE_CONTENT`, and errors as `error.type` without the message.
- Never hold a span current across a `yield`; iterate the generator through
  `telemetry.within` instead.

## Tests

| Level | Where | Needs | Run |
|---|---|---|---|
| unit | `tests/unit` | nothing | `pytest -m "not integration and not e2e"` |
| integration | `tests/integration` | migrated Postgres at `TEST_DATABASE_URL` | `pytest -m integration` |
| e2e | `tests/e2e` | same; `E2E_LLM=local` adds a real Ollama model | `pytest -m e2e` |

- Markers are applied by directory in `tests/conftest.py`.
- Tests that touch Postgres only run against a database named `*_test` (and the eval runners
  against `*_eval` / `*_test`); the guard refuses anything else, because they truncate tables.
- Fakes (scripted models, in-memory toolboxes, recording exchanges) instead of mocks; the
  network is never called from unit tests.
- Test names: `test_<what>_<condition>_<expected>` when it adds clarity.

## Git

- Small commits, one logical change each, type-prefixed subject: `add:`, `fix:`,
  `refactor:`, `test:`, `docs:`, `chore:`.
- `dev` is the working branch; feature branches start from it. `release/x.y` is cut from `dev`;
  `main` is production. Never commit straight to `main`.
