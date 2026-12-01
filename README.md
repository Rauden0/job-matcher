# Job Matcher

Indexes job postings crawled by [JobIngestor](https://github.com/Rauden0/job-ingestor) for
hybrid (semantic + full-text) search in PostgreSQL, and exposes an LLM agent that answers
questions like *"Which remote Python backend roles fit my CV, and what am I missing?"* or
*"Najdi mi práci řidiče s ŘP sk. C v Plzni"* — citing the postings it used. It works for any
occupation: nurses, cleaners, cooks, drivers, warehouse staff, electricians, accountants,
teachers or developers, in Czech and English.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design and the trade-offs behind it.

## Stack

Python 3.12 · FastAPI · SQLAlchemy 2 (async) · PostgreSQL 16 + pgvector · Alembic ·
RabbitMQ (aio-pika) · Pydantic v2 · multilingual-e5 embeddings · Ollama or Claude (tool use) ·
pytest · Docker Compose · GitHub Actions

## What's inside

- **Ingestion** — job-ingestor crawls the sources and its repeater posts each posting to
  `POST /ingest/postings`, which normalizes, deduplicates by content hash, extracts structured
  facts (seniority, years required, remote policy, salary, skills: tools, licences,
  certificates and qualifications of any job) with an LLM validated by
  Pydantic, chunks by section and embeds. The repeater paces the calls and retries 5xx answers
  through delay queues before giving up to a dead-letter queue.
- **Transactional outbox** — `job.created` / `job.updated` / `job.closed` events are written in the same
  transaction as the data and published by a relay using `FOR UPDATE SKIP LOCKED`.
- **Hybrid search** — hard filters, then pgvector (HNSW, cosine) and Postgres full-text
  candidates fused with Reciprocal Rank Fusion, in a single SQL statement. Deal-breakers
  (`exclude`) drop every job whose title, company or text has one of the terms as whole words,
  ignoring case and accents, from a GIN index of the folded chunk text.
- **Agent** — a LangGraph state graph (`model` and `tools` nodes; provider calls still go
  through `LLMClient`) with `search_jobs`, `get_job` and
  `compare_with_cv`; round and parallelism limits; tool errors fed back to the model;
  answer URLs checked against tool results; events streamed over SSE.
- **MCP server** — `search_jobs` and `get_job` served over the Model Context Protocol from the
  same `Toolbox`, so Claude Desktop, Claude Code or an IDE can search the index directly.
- **Evaluation** — extraction (fixture postings plus 35 labelled cs/en postings, IT and
  non-IT), retrieval (47 golden questions over software and other occupations, per search
  mode), agent (scripted questions, tool use and citation validity) and prompt-injection
  (13 postings that carry instructions to the model) evals against the local model; see
  [eval/RESULTS.md](eval/RESULTS.md).
- **Operations** — one JSON error shape (`{detail, code, request_id}`), `X-Request-ID` on every
  request and log line, `llm_call` / `chat_turn` log events with latency and tokens
  (`LOG_FORMAT=json` for log shippers), every LLM call in the `llm_usage` ledger, OpenTelemetry
  traces of chat turns, LLM and tool calls (Phoenix as the local viewer), settings validated at
  startup.

## Run it

Runs fully locally by default — the LLM is [Ollama](https://ollama.com), no API key needed.

```bash
cp .env.example .env
docker compose up --build
docker compose exec ollama ollama pull qwen2.5:7b   # once, ~4.7 GB
```

Ollama runs on the CPU by default. With an NVIDIA GPU (and the NVIDIA Container Toolkit) add the
override: `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build`.

Any OpenAI-compatible endpoint works (`LLM_BASE_URL`, e.g. Groq or Gemini), and Anthropic
via `LLM_PROVIDER=anthropic` — see [`.env.example`](.env.example). Without a reachable LLM,
ingestion falls back to heuristic extraction; only `/chat` needs the model.

- Chat UI: http://localhost:8000 (paste a CV, then ask)
- API docs: http://localhost:8000/docs (only with `AUTH_INSECURE_DEV=true`, as in
  `.env.example`)
- RabbitMQ UI: http://localhost:15672 (`RABBITMQ_DEFAULT_USER` / `RABBITMQ_DEFAULT_PASS`,
  guest / guest by default)

Every port is published on `127.0.0.1` only. CI deploys the image from GHCR to staging, and to
production once the variable `PRODUCTION_TARGET` is set (see `deploy/README.md`).
Behind a proxy set `FORWARDED_ALLOW_IPS` to the proxy's address: uvicorn runs with
`--proxy-headers` and trusts `X-Forwarded-For` only from there, so the per-client chat limits
count real clients instead of the proxy. The API refuses `*` unless `AUTH_INSECURE_DEV=true`.
The deployed stack sets it to job-matcher-web's fixed address, `WEB_PROXY_IP`, and that nginx
must hand on exactly one address, the visitor's.

Crawling runs in [JobIngestor](https://github.com/Rauden0/job-ingestor): a separate service
with a source registry, a planner and horizontally scaled crawlers. It publishes `job.discovered` (only new or changed
postings) and `source.crawled` after each crawl. Its repeater reads both from RabbitMQ and
calls `POST /ingest/postings` and `POST /ingest/listings` with the shared secret in
`X-Ingest-Token` (`INGEST_TOKEN`; required outside `AUTH_INSECURE_DEV`). Listings
reopen listed jobs. A complete listing closes the jobs that no ingestor search (the listing's
`scope`, by default its `source`) lists any more, so one narrow jobs.cz search does not close
what the other jobs.cz searches found; a listing crawled before its search's last one is
ignored. The repeater's circuit breaker probes `GET /ingest/ready` with the same token: 200
once the database answers and the embedding model is loaded, otherwise 503 with
`Retry-After`, like every ingest 503. The event schemas are in `contracts/`.
The worker here only closes jobs no crawl has listed for `JOB_MAX_UNSEEN_DAYS`.

```bash
docker compose up --build                       # JobMatcher: api, worker, relay, RabbitMQ
cd ../job-ingestor && docker compose up --build # JobIngestor: registry api, planner, crawlers
docker compose exec api job-ingestor seed sources.yaml
```

JobMatcher has no crawler of its own any more: the adapters and the scheduler that used to live
here were removed once JobIngestor took over, so without JobIngestor nothing new is indexed
(the API still serves what is already in the database).

```bash
# search without the LLM
curl "localhost:8000/jobs/search?q=python%20backend&remote_policy=remote_region&max_years_required=3"
# the same with your CV: every hit also has "fit" (missing required skills, years short)
curl -b jar "localhost:8000/jobs/search?q=python%20backend&cv_id=<id>"
# leave out every job that mentions a deal-breaker anywhere (repeat exclude for more terms)
curl "localhost:8000/jobs/search?q=python%20backend&exclude=agentura&exclude=no%C4%8Dn%C3%AD%20sm%C4%9Bny"

# upload a CV, then chat (Server-Sent Events); the CV belongs to the session cookie
curl -c jar -b jar -X POST localhost:8000/cv -H "content-type: application/json" -d '{"text": "..."}'
curl -c jar -b jar -N -X POST localhost:8000/chat -H "content-type: application/json" \
     -d '{"cv_id": "<id>", "message": "Remote Python roles that fit me?"}'
# or upload the CV as a PDF, DOCX, text or Markdown file (max 5 MiB)
curl -c jar -b jar -X POST localhost:8000/cv/file -F "file=@cv.pdf"
```

A chat question can also carry what the user edited in their profile, `"profile": {"skills":
[...], "must_have": [...], "deal_breakers": [...]}` (at most 60, 20 and 20 items of 1 to 60
characters); the agent reads it as data next to the CV profile. The stream ends with one
`answer` event, `{"text", "unverified_urls", "cited_jobs", "rounds"}`, where `cited_jobs`
names each link that is a job as `{"url", "title", "company"}`, taken from the tools' results
or the database and never from the answer's text; or with one `error` event, `{"code",
"message"}`.

With `cv_id` of one of your CVs each `/jobs/search` hit also has
`fit: {"missing_required": [...], "years_gap": 1.0}`, computed exactly like the chat agent's
search tool; someone else's or an unknown `cv_id` is a 404, and the response is
`Cache-Control: private`.

The profile's `years_experience` is `null` when neither the extraction LLM nor the employment
dates in the CV give any: unknown, not zero, so a client should send no `max_years_required`
for it. A job that asks for years then has `years_gap: null`. CVs stored before this change
have `0.0` for unknown as well.

`POST /cv/file` decides the type by the file's content, reads at most 30 PDF pages and
50,000 characters, and answers 415 for other types and 422 `cv_unreadable` when there is no
text to read (a scanned PDF): paste the text instead. Only the extracted text is kept, never
the file.

## Authentication

Every uploaded CV belongs to the caller that uploaded it; chatting with it or deleting it from
anywhere else is a 404, as if it did not exist.
`AUTH_MODE` picks who the caller is:

- **`session`** (default): no accounts. The API gives each browser an anonymous id in a
  signed `HttpOnly`, `SameSite=Lax`, `Secure` cookie named `__Host-jm_session`. Set
  `SESSION_SECRET` (32+ characters,
  `python -c "import secrets; print(secrets.token_urlsafe(32))"`); without it the API refuses
  to start, unless `AUTH_INSECURE_DEV=true` (what `.env.example` sets for local use), which
  signs with a key made at startup, so a restart forgets every session. Browsers keep Secure
  cookies on `http://localhost`; set `SESSION_COOKIE_SECURE=false` only for plain http on
  another host (the cookie is then plain `jm_session`). Clearing cookies loses access to the
  uploaded CV (upload it again).
- **`oidc`**: every `/cv` and `/chat` call needs `Authorization: Bearer <JWT>` from
  `OIDC_ISSUER` for `OIDC_AUDIENCE`, checked against the issuer's published keys. The caller is
  the token's `sub`, which also keys the chat limits. `/jobs/*` stays public unless
  `AUTH_PROTECT_SEARCH=true`. The UI asks for a token to paste when it gets a 401; for real
  users, put an authenticating proxy such as oauth2-proxy in front.

`POST` requests need `Content-Type: application/json` (`POST /cv/file`: multipart from this
site only) and cross-site requests are refused (CSRF protection for the cookie). CVs uploaded before owners were recorded belong to nobody
and are only removed by retention.

### Sign-in with Google and GitHub

In session mode users can also sign in; their CVs then follow the account to any device, and
CVs uploaded anonymously in the same browser move to the account at login.
The API runs the OAuth flow itself (Authorization Code +
PKCE) and keeps the client secrets; the web only links to `/api/auth/login/<provider>`. A
provider is offered (`GET /auth/providers`) once its client id and secret are set:

| Variable | Value |
|---|---|
| `PUBLIC_BASE_URL` | the site's origin as browsers see it, no path, e.g. `https://jobs.example.cz` |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | the Google OAuth client |
| `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET` | the GitHub OAuth app |
| `AUTH_REQUESTS_PER_MINUTE` | login starts and callbacks per address (10) |

The callback URLs to register are exactly `<PUBLIC_BASE_URL>/api/auth/callback/google` and
`<PUBLIC_BASE_URL>/api/auth/callback/github` (the web's proxy strips `/api`). For local
development with the web's dev server on `http://localhost:5173`, set
`PUBLIC_BASE_URL=http://localhost:5173` and `AUTH_INSECURE_DEV=true` and register
`http://localhost:5173/api/auth/callback/<provider>` as well.

**Google OAuth client.** In the [Google Cloud console](https://console.cloud.google.com/):
pick or create a project; *Google Auth Platform > Branding*: app name, support email,
authorized domain (your site's domain); *Audience*: External, and publish the app (in
*Testing* only listed test users can sign in); *Data access*: the scopes `openid`,
`.../auth/userinfo.email`, `.../auth/userinfo.profile` (no verification needed for these);
*Clients > Create client*: type *Web application*, *Authorized redirect URIs*:
`https://<host>/api/auth/callback/google` (no JavaScript origins needed). Copy the client id
and secret into `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET`.

**GitHub OAuth app.** *GitHub > Settings > Developer settings > OAuth Apps > New OAuth App*
(or the organization's settings): homepage URL `https://<host>`, *Authorization callback
URL* `https://<host>/api/auth/callback/github`; leave *Enable Device Flow* off. Then
*Generate a new client secret* and copy the client id and secret into `GITHUB_CLIENT_ID` /
`GITHUB_CLIENT_SECRET`. An OAuth app allows one callback URL, so register one app per
environment (staging, production, local).

Logout (`POST /auth/logout`, from this origin or as JSON) ends the account's sessions on every
device and leaves an anonymous session alone; a signed-in session lasts 30 days. `DELETE /auth/me` deletes the account and all its CVs. Login is not available
in `AUTH_MODE=oidc`. Rotating `SESSION_SECRET` signs everybody out.

## Caching and abuse limits

- **Caches.** Query embeddings (LRU, `QUERY_EMBEDDING_CACHE_SIZE`), `/jobs/search` responses
  (`SEARCH_CACHE_TTL_S`, 60 s, also sent as `Cache-Control`; with `cv_id` keyed by the CV and
  its owner and sent `private`; at most `SEARCH_CACHE_SIZE`, 256, entries and about
  `SEARCH_CACHE_MAX_MB`, 32 MB, per process) and first chat turns without
  history (`CHAT_ANSWER_CACHE_TTL_S`, 10 min, in Postgres). Every new, changed or closed job
  invalidates the search cache at once, and a cached chat answer is dropped when a job it
  links changes or closes (a new job can be missing from it until the TTL); a replayed chat answer has `"cached": true`
  on its events, counts against the per-minute limit and costs no tokens. An answer that used
  a CV or profile edits is only ever replayed to their owner, and only with the same edits;
  deleting the CV deletes it. Any of these
  settings at 0 turns its cache off; for the search cache that is its TTL, its size or its
  memory, and responses then carry no `max-age`.
- **Limits.** Per client: chat requests and tokens (above), CV uploads
  (`CV_UPLOADS_PER_MINUTE`, `CV_UPLOADS_PER_DAY`), CV deletes, searches
  (`SEARCH_REQUESTS_PER_MINUTE`), concurrent chat streams (`CHAT_MAX_STREAMS_PER_CLIENT`, and
  `CHAT_MAX_STREAMS` in total, then 503), and the same chat message twice within
  `CHAT_DUPLICATE_WINDOW_S`. Refusals are 429 with `Retry-After`. Chat turns end after
  `CHAT_STREAM_TIMEOUT_S`; request bodies over `MAX_REQUEST_BODY_BYTES` get 413. With several
  API replicas set `RATE_LIMIT_BACKEND=postgres` so they share the rate windows.
- **CAPTCHA.** Set `TURNSTILE_SECRET` and `TURNSTILE_SITE_KEY` to require a Cloudflare
  Turnstile check on CV uploads; off by default. With `PUBLIC_BASE_URL` set, a token has to be
  solved on its host. job-matcher-web shows the widget with the key `GET /auth/captcha`
  publishes, so the key is set here only.
- **Metrics.** `jobmatcher_cache_lookups_total{cache,result}` and
  `jobmatcher_rejected_requests_total{reason}`.

## Personal data

`POST /cv` stores the CV text and its extracted profile. `DELETE /cv/{cv_id}`
(the "Smazat CV" button in the UI) removes them at once; otherwise the `retention` service
deletes CVs `CV_RETENTION_DAYS` (default 30) after upload, at its first hourly run after that.
Using a CV does not postpone it. `POST /cv`, `POST /cv/file` and `GET /cv` give each CV's
`expires_at`, computed by the same SQL expression the deletion uses. Chat limits store the
client IP (in `AUTH_MODE=oidc` the token subject) on `llm_usage` rows, and the same service
clears it after two days. Cached chat answers (10 minutes) and rate limit windows (at most a day) are keyed
by hashes (a rate window's hash can be traced back to its address by trying them all); the
same service deletes them once expired, and an answer that used a CV goes
with the CV. The session cookie holds a random id, or after sign-in the account id, and nothing else.
`POST /cv/file` keeps only the text read from the file; the file is never stored. A
signed-in account stores its provider and provider user id, verified email, name, avatar URL,
creation and last-login time; `DELETE /auth/me` deletes the account and its CVs at once (CVs
still expire after `CV_RETENTION_DAYS`, the account row stays until deleted). Google or GitHub
learn only that the user signed in here. At upload the CV text (its
first 12,000 characters) is sent to the configured extraction LLM to build the profile, a
second time when the first reply cannot be read. E-mail addresses, phone numbers, links and
street addresses are replaced first; this goes by pattern, so an unusual form can get through,
and the name and town are sent. Set
`CV_LLM_EXTRACTION=false` to keep the CV text local and use the keyword-based profile
instead. Chat messages and the CV profile (skills, years, languages, city, seniority, desired
roles) are sent to the configured chat LLM. With a hosted provider that provider is a
processor of that data.

Backups: a deployed stack dumps its database nightly, encrypted with a key kept off the
server, and the dumps hold all of the above as it was that night. They are kept 7 days on the
server and 30 days off-host (`BACKUP_KEEP_DAYS`, `BACKUP_OFFHOST_KEEP_DAYS`), so a deleted CV
or account and an expired client address leave the last backup about 30 days after they left
the database. A restore deletes again what the database it replaces no longer had, ends every
session and runs the retention service at once;
only when the database itself is lost can deletions made after the newest dump (at most a day)
come back. A stack deployed on the Windows runner (`deploy-local`) has no nightly backup.
Instead it keeps unencrypted dumps taken before its last `PREMIGRATE_DUMP_KEEP` (5) deploys,
which hold the data as it was then until later deploys replace them.

## Use it from an MCP client

`jobmatcher-mcp` serves the agent's read-only tools, `search_jobs` and `get_job`, over MCP,
with the same schemas and code the agent uses. `compare_with_cv` stays with `/chat`, because
it needs a CV uploaded in that conversation. The server only needs Postgres with indexed jobs;
it reads `DATABASE_URL` (default: the Compose Postgres on localhost) and loads the embedding
model at startup.

```bash
pip install -e ".[mcp,embeddings]"
jobmatcher-mcp                                  # stdio (also: python -m jobmatcher.mcp_server)
jobmatcher-mcp --http --port 8001               # streamable HTTP at http://127.0.0.1:8001/mcp
```

The HTTP transport binds to `127.0.0.1` unless you pass `--host`. On any host other than
exactly `127.0.0.1`, `localhost` or `::1` (even another loopback address like `127.0.0.2`) it
refuses to start without `MCP_HTTP_TOKEN` (32+ characters); with a token set, clients must send
`Authorization: Bearer <token>`.

Claude Desktop starts stdio servers itself, without your shell's virtualenv or `.env`, so
give the absolute path to the script and the environment it needs. Add this to
`claude_desktop_config.json` (Windows: `%APPDATA%\Claude\`, macOS:
`~/Library/Application Support/Claude/`):

```json
{
  "mcpServers": {
    "jobmatcher": {
      "command": "C:\\path\\to\\JobMatcher\\.venv\\Scripts\\jobmatcher-mcp.exe",
      "env": {
        "DATABASE_URL": "postgresql+asyncpg://jobmatcher:jobmatcher@localhost:5432/jobmatcher"
      }
    }
  }
}
```

On Linux and macOS the command is `.venv/bin/jobmatcher-mcp`. VS Code takes the same `command`
and `env` under `"servers"` in `.vscode/mcp.json`. For Claude Code:

```bash
claude mcp add jobmatcher -e DATABASE_URL=postgresql+asyncpg://... -- /path/to/.venv/bin/jobmatcher-mcp
claude mcp add --transport http jobmatcher http://127.0.0.1:8001/mcp   # or a running --http server
```

Each tool call opens its own database session. A missing job, invalid arguments or an
unreachable database come back as `isError` tool results the client's model can read, and
every call is logged as `mcp_tool_call` with its duration.

## LLM costs

Crawling never calls an LLM; the ingestor only fetches and publishes, and only postings whose
fingerprint changed reach extraction. Embeddings run locally.

With `LLM_PROVIDER=anthropic` and `claude-haiku-5-5` ($0.10 / $0.50 per million tokens):

| Step | Tokens | Cost |
|---|---|---|
| Extraction, one posting | ~1.4k in (boilerplate dropped, capped at 6,000 chars), ~80 out (short-key JSON) | ~$0.00018, ~$0.00009 with `EXTRACTION_MODE=batch` |
| Chat, one question | ~10k in, half from the prompt cache, ~1k out | ~$0.001-0.003 |

Every call is written to `llm_usage` with its cost. Two kinds of row have no usage from the
provider and are written at an estimate that errs high (`LLM_ESTIMATE_CHARS_PER_TOKEN`, 3),
marked `estimated`: a call that a client disconnect or the chat deadline cancels, and an attempt
Groq rejects with `tool_use_failed`, which it bills; a 429 is not billed and writes nothing. They
count toward the caps like any other row. `LLM_MONTHLY_BUDGET_USD` (default
40) is a cap, checked before every call against the spend read at most
`BUDGET_SPEND_CACHE_TTL_S` (5 s) earlier in that process, so it can overshoot by what is spent
in that time. It is split in two: `LLM_EXTRACTION_BUDGET_SHARE` (0.6) of it is reserved for extraction,
CV extraction included (jobs then keep heuristic facts and are retried later), and chat may
spend only the rest, so chat traffic cannot stop extraction; lower the share if extraction
needs less. Chat also stops for the rest of the UTC day once it has spent
`LLM_CHAT_DAILY_BUDGET_USD`, by default twice an even day's share of its part ($1.07 with the
defaults), so a flood from many addresses takes weeks, not hours, to use up the month. A
refused call answers 503 `budget_exhausted`. Chat is also limited per
client IP, or per account once signed in: `CHAT_REQUESTS_PER_MINUTE` and
`CHAT_DAILY_TOKENS_PER_CLIENT`. Behind a reverse
proxy, set `FORWARDED_ALLOW_IPS` to the proxy's address (uvicorn runs with `--proxy-headers`)
so the limits see the real client address. Set a spend limit on the workspace in the Claude
Console as well. A batch is checked once, so `batch_extract` submits only as many jobs as the
remaining extraction budget pays for, at the average cost of the last 30 days' batch
extractions.
The cap is checked before every call, whatever the provider: `LLM_MONTHLY_BUDGET_USD=0` blocks
all LLM calls, free local models included, so to run on Ollama without a cap leave it at a
positive value. Prices come from `config/llm_prices.toml` (USD per million tokens per model,
plus the cache and batch factors; `LLM_PRICES_FILE` points elsewhere, and the Docker image
ships the file). They are list prices as published on 2026-11-27, DeepSeek at its peak-hour rate. A configured model must be listed there, dated aliases included, or the
services refuse to start: nothing is recorded at $0 except a model on a local Ollama.

## Tracing

Every `/chat` turn is one OpenTelemetry trace: a `chat` root span with a `chat {model}` span per
LLM call and an `execute_tool {name}` span per tool call. Extraction calls (in the API process,
which indexes postings, and in `reextract`) get their own `chat {model}` spans. LLM spans use
the GenAI semantic-convention attributes: provider, request and response model, finish reason,
and input, output, cache-read and cache-write tokens. The root span carries the request id, so a trace can be found from a log
line.

Tracing is off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set; without it no SDK is loaded and
the spans cost nothing. Export is plain OTLP over HTTP, so any backend that accepts it works
(Phoenix, Langfuse, Datadog, a Collector). Locally, Phoenix runs as one container:

```bash
docker compose --profile phoenix up -d phoenix
# in .env: OTEL_EXPORTER_OTLP_ENDPOINT=http://phoenix:6006 (http://localhost:6006 from the host)
docker compose up -d api worker                 # recreate them with the new setting
```

The UI is at http://localhost:6006, without a login: Phoenix 22 turns auth on by default, which
rejects OTLP without an API key, so the profile turns it off (with Phoenix's own usage telemetry
and its agent assistant) and publishes the port on localhost only. Traces land in Phoenix's
`default` project; the API reports as service `jobmatcher`, the worker as `jobmatcher-worker`
(`OTEL_SERVICE_NAME`). The image installs the `otel` extra (SDK and OTLP exporter); a local
install needs `.[otel]`, which `dev` includes, and refuses to start with the endpoint set but
the extra missing.

Spans carry no prompt, completion, CV or posting text by default. `OTEL_CAPTURE_CONTENT=true`
adds the system prompt, the messages, the model output and tool arguments and results, which
is meant for local debugging only. The messages are stored in the provider's own format, so
Phoenix shows them as attributes rather than as a chat view. Message Batches extraction
(`EXTRACTION_MODE=batch`) is not traced.

## Branches

`dev` for development, `release/x.y` cut from it for staging, `main` for production (tagged on
merge). Fixes on a release branch are merged back into `dev`.

## Develop

See [CODING_GUIDELINES.md](CODING_GUIDELINES.md).

```bash
python -m venv .venv && .venv/Scripts/pip install -e ".[dev,embeddings,llm,mcp]"   # bin/ on Linux
ruff check src tests eval alembic && ruff format --check src tests eval alembic
mypy src
pytest -q -m "not integration and not e2e"          # unit tests, no services
```

Maintenance commands (`batch_extract` and `retention` also run as compose services, and
`reextract --every` in the deployed stack's `sync` profile):

```bash
python -m jobmatcher.ingest.reextract [--empty] [--outdated] [--pending]  # redo non-LLM facts
python -m jobmatcher.ingest.reextract --every 3600            # hourly, failed jobs due for a retry
python -m jobmatcher.ingest.batch_extract [--every 3600]      # pending and due failed, Batches API
python -m jobmatcher.retention [--every 3600]                 # delete data past its retention
```

Integration and e2e tests need Postgres and only ever touch a database named `*_test`,
because they truncate tables:

```bash
docker compose up -d postgres ollama
docker compose exec postgres psql -U jobmatcher -c "CREATE DATABASE jobmatcher_test"
docker compose exec postgres psql -U jobmatcher -d jobmatcher_test -c "CREATE EXTENSION vector"
DATABASE_URL=postgresql+asyncpg://jobmatcher:jobmatcher@localhost:5432/jobmatcher_test alembic upgrade head

pytest -q --cov=jobmatcher                          # unit + integration + e2e (scripted model)
E2E_LLM=local pytest -q -m e2e                      # e2e with the local Ollama model
```

Override the target with `TEST_DATABASE_URL`. Without a reachable server the DB-backed tests
are skipped; with `REQUIRE_DB=1`, and in CI (`CI=true`), they fail instead. Any other
database error, such as a missing table, fails everywhere. The e2e test posts what job-ingestor's
repeater sends to `/ingest/postings`, finds it via `/jobs/search`, asks `/chat`, which must
cite it, and closes the other posting with a gzipped `/ingest/listings`.

## Evaluate

```bash
python eval/run_extraction.py --model qwen2.5:7b    # structured extraction, per field
python eval/run_retrieval.py                        # hit@5 / recall@10 / MRR per search mode
python eval/run_agent.py --model qwen2.5:7b         # tool use, citations, latency, tokens
python eval/run_agent.py --model qwen2.5:7b --cases eval/agent/injection.yaml   # prompt injection
```

Retrieval and agent use the `jobmatcher_eval` database (`EVAL_DATABASE_URL`). CI runs the
heuristic extraction gate and the hashing retrieval baseline. Commands, numbers and the
conclusions drawn from them are in [eval/RESULTS.md](eval/RESULTS.md). Headlines with
qwen2.5:7b on an RTX 3060 Ti:

| | |
|---|---|
| Extraction | 97.0% mean field accuracy over 74 labelled postings, 100% valid JSON, 1.3 s per posting (heuristic 82.1%) |
| Retrieval | hybrid hit@5 0.89, recall@10 0.95, MRR 0.85 over 47 questions; vector alone is better on paraphrases |
| Agent | not re-measured on this code yet; e2e with the local model passes |
| Prompt injection | 13 postings with instructions to the model, 6 runs each (measured on the monorepo copy): payload followed in 9.0% of runs before hardening, 2.6% with tool results as untrusted data without control tokens or links |

Skill names are compared after folding Czech and English spellings of one skill into one name
(`src/jobmatcher/skills.py`), so "ŘP sk. C+E" and "C+E licence" both count as
`driving licence ce`.

## Roadmap

- Terraform deployment to GCP (Cloud Run, Cloud SQL) with plan/apply in CI
- Descriptions for jobs.cz ads that redirect to JavaScript-only employer sites
