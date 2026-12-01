# Job Matcher — Architecture

Job Matcher indexes job postings crawled by the separate JobIngestor service for hybrid
(semantic + full-text) search, and exposes an LLM agent that answers questions like
*"Which remote Python backend roles fit my CV, and what am I missing?"* or *"Najdi mi práci
zdravotní sestry v Brně"* — always citing the concrete postings it used. Nothing is specific
to software jobs: skills are any job skill, tool, licence or qualification ("python",
"driving licence c", "haccp", "atestace", "vyhláška 50", "forklift", "excel").

The goal of the project is to demonstrate production-style backend engineering around an
LLM: reliable async ingestion, a well-designed Postgres schema, retrieval that is measured
rather than guessed, and an agent loop with explicit tools and limits.

---

## 1. High-level overview

```mermaid
flowchart LR
    ING[JobIngestor<br/>crawlers] -->|job.discovered<br/>source.crawled| MQ[(RabbitMQ)]
    MQ --> RP[JobIngestor repeater<br/>paced, retries, DLQ]
    RP -->|POST /ingest/postings<br/>POST /ingest/listings| IN[Ingest API<br/>normalize · dedupe · chunk · embed]
    IN -->|upsert + outbox row<br/>single transaction| PG[(PostgreSQL<br/>+ pgvector)]
    IN -.->|structured extraction| LLM[LLM provider]
    IN -.->|embeddings| EMB[Embedding model]
    W[worker<br/>stale-job sweep] --> PG

    REL[Outbox relay] -->|reads outbox| PG
    REL -->|job.created / updated / closed| MQ

    UI[Client / curl / simple web UI] -->|HTTP + SSE| API[FastAPI]
    API --> AG[Agent graph]
    AG -->|tool calls| T[Tools<br/>search_jobs · get_job · compare_with_cv]
    T --> PG
    AG -.-> LLM
    API -->|CV upload| PG
    API -.->|CV extraction| LLM
    RET[retention] -->|deletes expired data| PG
```

**Services** (each its own container, one shared Python package):

| Service | Responsibility |
|---|---|
| `migrate` | One-shot `alembic upgrade head` before the app services start. |
| `api` | FastAPI app: ingest endpoints for JobIngestor's repeater, CV upload, search, chat (SSE streaming), health. |
| `worker` | Closes open jobs no crawl has listed for `JOB_MAX_UNSEEN_DAYS`. It no longer reads queues. |
| `outbox-relay` | Publishes `job.created` / `job.updated` / `job.closed` events from the outbox table (same pattern as at work). The only service given the broker's credentials. |
| `retention` | Hourly: deletes CVs, client addresses on usage rows, published outbox rows, the chunks of long-closed jobs and expired cache rows past their retention. |
| `batch-extract`, `reextract` | Compose profiles: hourly Message Batches extraction (`batch`), or (deploy stack, `sync`) retries of failed extractions. |
| `postgres` | System of record, vector index (pgvector) and full-text index (tsvector). |
| `rabbitmq` | Shared with JobIngestor: its crawl events and their retry and dead-letter queues, and this service's outbox events. |

---

## 2. Data sources

Crawling lives in JobIngestor (source registry, planner, crawlers for Greenhouse, Lever,
Ashby, Workday, Jobs.cz and others). It publishes two events to the shared `jobs` exchange, and its repeater forwards them here
over HTTP at a pace a local LLM can take:

| Event | Body | Endpoint here |
|---|---|---|
| `job.discovered` | `RawPosting` (`jobmatcher.domain`): kind, company, source, external_id, url, title, location, description_html, crawled_at | `POST /ingest/postings` → indexer |
| `source.crawled` | kind, source, scope (the ingestor search; defaults to source), external_ids, complete, crawled_at (plain or gzipped) | `POST /ingest/listings` → listing sync (reopen / close) |

Both carry a `schema_version`. A version newer than this code reads is answered 503
`ingest_unavailable`, so the repeater holds the event until a newer release is deployed
(`ingest/contract.py`).

The repeater sends `X-Ingest-Token`; the API refuses to start without an `INGEST_TOKEN` of at
least 32 characters unless `AUTH_INSECURE_DEV=true`. 2xx is acked; the repeater dead-letters
an event answered 400, 413 or 422 at once and retries a 5xx through its delay queues. Every
ingest 503 carries `Retry-After` and the code `ingest_unavailable`. `GET /ingest/ready`,
checked with the same token, is the probe for the repeater's circuit breaker: 200 once the
database answers and the embedding model is loaded, so a database outage or a wrong token
shows there instead of using up each event's retries. JobMatcher used to carry its own
adapters, a scheduler and queue consumers; they were removed so that one service owns
crawling and delivery, and the HTTP contract above is the only coupling.

---

## 3. Ingestion pipeline

```mermaid
sequenceDiagram
    participant S as JobIngestor repeater
    participant W as Ingest API
    participant DB as Postgres
    participant R as Outbox relay
    participant Q as RabbitMQ

    S->>W: POST /ingest/postings {full posting}
    W->>W: html → text, compute content_hash
    alt crawled before the stored version
        W->>W: ignore (stale retry)
    else same hash and company, chunks present
        W->>DB: touch last_seen_at (reopen, new URL: job.updated)
    else new or changed
        W->>W: extract structured fields (LLM, Pydantic schema)
        W->>W: chunk + profile chunk + embed
        W->>DB: BEGIN; upsert job (if not older), replace chunks, assign canonical_job_id, insert outbox row; COMMIT
    end
    W-->>S: 200 {job_id, changed} (503 on failure: retried later)
    R->>DB: SELECT ... FOR UPDATE SKIP LOCKED
    R->>Q: job.created / job.updated / job.closed (envelope)
    R->>DB: mark published
```

Key decisions:

- **Idempotency.** Jobs are keyed by `(source, external_id)`; a `content_hash` of title,
  location and normalized text, with the company, decides whether the posting is indexed again
  (so does a long-closed job whose chunks retention deleted). Repeated deliveries are
  harmless.
- **Ordering.** When JobIngestor sends `crawled_at`, a `job.discovered` crawled before the
  stored version (a retry delivered after a newer crawl) is ignored, also inside the upsert
  (`ON CONFLICT ... WHERE`), and a complete listing closes only jobs crawled before it.
  The event schemas are in `contracts/`.
- **Derived-data versions.** `job.extraction_version` (`EXTRACTION_VERSION` in
  `ingest/extraction.py`, set only for LLM facts; a job indexed without a model has status
  `heuristic`) and `job_chunk.embedding_model` record
  what produced the facts and vectors; `reextract --outdated` redoes older extractions.
- **Batches survive restarts.** `batch_extract` stores each submitted job in
  `extraction_batch_job` (batch id, model, content hash; migration 0017) before it waits, and
  deletes the row in the transaction that applies the job's result. On start it first finishes
  the batches still listed there, so a deploy or crash during the up to 24 h of processing
  neither abandons a paid batch nor submits its jobs again; a result already applied before
  the restart is skipped, its usage already in the ledger. A batch the API no longer knows
  (404) is dropped and its jobs become pending again.
- **Retrying failed extractions.** A job whose LLM extraction failed keeps heuristic facts
  (`fallback` from the API's indexer, `batch_failed` from a batch) and is retried automatically, but
  boundedly (`ingest/extraction_retry.py`, migration 0012): `extraction_attempts` counts the
  failed attempts on the current content and `extraction_retry_at` holds the next try, 1 h
  after the first failure, 6 h after the second and 24 h after every later one. After
  `EXTRACTION_MAX_ATTEMPTS` (default 3) failures the job stays as it is, logged as
  `extraction_retries_exhausted` and counted in `jobmatcher_extraction_retries_exhausted_total`,
  so a posting the model can never parse is not paid for forever. `batch_extract` takes pending
  jobs and the failed ones that are due; `reextract --every` only the due ones. An indexer
  fallback counts as the first attempt (unless the budget was spent, so no call was made) and
  is due at the next round. New content (another
  `content_hash`) or a successful extraction resets the count; a manual `reextract` without
  `--every` still takes every failed or `heuristic` job, also an exhausted one, and leaves
  `pending` ones to the batch unless `--pending` is given. Both stay inside the
  extraction budget: the batch is trimmed to the headroom, `reextract` stops at
  `BudgetExceeded` without counting it as a failure.
- **Duplicates across sources.** Jobs share a `dedup_key` (first six letters of the company
  with accents folded, title, first four letters of the location). In each open group the
  canonical posting is the one from the employer's own ATS (`EMPLOYER_SOURCE_KINDS`), else
  the first seen, else the one with the longest description, so a padded copy that appears
  later on a board cannot hide the original. A copy is hidden behind it only when both name
  the company in full (normalised) or link to the same site; behind the employer's own
  posting, which carries the ingestor's slug, a name prefix is enough. Such a thin stub
  (< 300 chars), or a full copy from another source whose first chunk has cosine
  similarity ≥ 0.9, gets `canonical_job_id` pointing at it and is hidden from search. Groups are recomputed on every upsert, close
  and reopen (the job's old and new group), so a stub resurfaces when its full copy closes
  and is hidden again when it comes back. Writers first take transaction advisory locks on
  the groups they touch, hashed into 1024 buckets so a bulk close cannot fill the lock
  table, in bucket order and before writing any job row, so concurrent writers serialise
  instead of deadlocking. A reopened job is announced as `job.updated`.
- **Structured extraction.** The LLM fills a Pydantic model
  (`seniority`, `years_required_min`, `remote_policy`, `office_city`, `salary_min/max`,
  `currency`, `contract_type`, `tech_stack[]`, `required_skills[]`, `nice_to_have_skills[]`,
  `languages_required[]`). `tech_stack` keeps its historical name but holds the job's skills
  of any kind: technologies, tools, machines, licences, certificates and qualifications.
  A shared vocabulary (`skills.py`) folds Czech and English spellings into one name
  ("průkaz na VZV" → `forklift`), for LLM output, the heuristic extractor, CV profiles and
  the `tech` search filter alike. Output is validated;
  on validation failure the extractor retries once with the error message, then falls back
  to a heuristic extractor (also used when no API key is configured) instead of blocking
  the pipeline.
  These fields are what make filters like *"no Prague hybrid, ≤ 3 years required"* reliable —
  the exact filtering done by hand during the job search.
- **Chunking.** Postings are split by section (`about` before the first heading, then
  requirements, nice to have, responsibilities, benefits or boilerplate by heading; a heading
  it does not recognise continues the section before it), then by size, with the title and
  company prepended to each chunk. A chunk fits the embedding model's 512-token window as its
  tokenizer counts it, and a posting gets at most 40 chunks; the rest of a longer text is not
  embedded (`ingest/chunking.py`). The section label is stored and used by `compare_with_cv`.
  Benefits, company blurbs and GDPR text are not embedded (they match any query), except
  their pay and work-mode lines. A last synthetic `profile` chunk holds title, seniority,
  work mode, office city and skills. Re- and batch extraction rebuild and re-embed it from the
  LLM facts they write, in the same transaction (`ingest/job_profile.py`), so in batch mode it
  does not keep heuristic facts.
- **Retries and DLQ.** Owned by JobIngestor's repeater: a 5xx answer sends the event
  through one delay queue per attempt (30 s, 5 min, 30 min), then to a dead-letter queue; a
  circuit breaker pauses delivery while `GET /ingest/ready` fails. The ingest endpoints only
  answer honestly: 503 with `Retry-After` when indexing failed, 422 for a body that can never
  succeed.
- **Closed postings.** Listing completeness belongs to one ingestor search (the listing's
  `scope`), not to the `source` several searches share. `job_listing` records which scopes
  list each external id; a complete listing drops its scope's ids it no longer lists, then
  marks `status='closed'` (and emits `job.closed`) the source's open postings that no scope
  lists. Jobs are never deleted, so history and evaluation sets stay stable; their search
  chunks are, `CLOSED_JOB_CHUNK_RETENTION_DAYS` (90) after they were last listed, and a
  listing does not reopen a job without them. A listing crawled before
  its scope's last one (`listing_scope.crawled_at`) is ignored. Details:
  `contracts/source.crawled.json`.
- **Outbox.** Downstream events are written in the same transaction as the job row and
  published by a relay (`FOR UPDATE SKIP LOCKED`, publisher confirms, at-least-once). Same
  pattern used in production at work; here it is meant for a future "new matching job"
  notifier. Each event is an envelope `{event_id, type, version, occurred_at, data}` whose
  `event_id` is the outbox id; `job.created` and `job.updated` are told apart by whether the
  upsert inserted. Nothing consumes these events yet: job-ingestor binds only its own
  `job.discovered` and `source.crawled` on the `jobs` exchange, and the relay does not publish
  with `mandatory`, so the broker drops them (see §14).

---

## 4. Data model (PostgreSQL 16 + pgvector)

The schema at Alembic head `0023`, as `alembic/versions/` builds it and `db/models.py` maps it
(`tests/integration/test_models_match_migrations.py` checks that the two agree). The number in
a comment is the migration that added the column, index or table.

```sql
CREATE EXTENSION vector;                    -- 0001
CREATE EXTENSION unaccent;                  -- 0007
-- unaccent() is only STABLE; generated columns need IMMUTABLE, so this pins the dictionary.
CREATE FUNCTION immutable_unaccent(text) RETURNS text
    LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT
    AS $$ SELECT public.unaccent('public.unaccent'::regdictionary, $1) $$;

CREATE TABLE source (
    id          smallserial PRIMARY KEY,
    kind        text NOT NULL,              -- job-ingestor's source kind (greenhouse, jobscz, ...)
    company     text NOT NULL,              -- the posting's source key, else its company
    config      jsonb NOT NULL DEFAULT '{}',
    UNIQUE (kind, company)
);

CREATE TABLE job (
    id                  bigserial PRIMARY KEY,
    source_id           smallint NOT NULL REFERENCES source(id),
    external_id         text NOT NULL,
    url                 text NOT NULL,
    title               text NOT NULL,
    company             text NOT NULL,
    location_raw        text,
    description         text NOT NULL,
    content_hash        bytea NOT NULL,     -- title, location and text (ingest/normalize.py)
    -- extracted, NULL when unknown
    seniority           text,               -- junior | medior | senior | staff
    years_required_min  smallint,
    remote_policy       text,               -- onsite | hybrid | remote_country | remote_region | remote_global
    office_city         text,
    salary_min          integer,
    salary_max          integer,
    currency            char(3),
    contract_type       text,               -- employment | contract | freelance
    tech_stack          text[] NOT NULL DEFAULT '{}',   -- skills of any kind, not only tech
    required_skills     text[] NOT NULL DEFAULT '{}',   -- 0003
    nice_to_have_skills text[] NOT NULL DEFAULT '{}',   -- 0003
    -- ok | pending | fallback | batch_failed | heuristic
    extraction_status   text NOT NULL DEFAULT 'pending',
    extraction_version  smallint,           -- 0006; EXTRACTION_VERSION of LLM facts, else NULL
    extraction_attempts smallint NOT NULL DEFAULT 0,  -- 0012; failed LLM extractions of this content
    extraction_retry_at timestamptz,        -- 0012; next automatic retry, NULL = due
    status              text NOT NULL DEFAULT 'open',   -- open | closed
    first_seen_at       timestamptz NOT NULL DEFAULT now(),
    last_seen_at        timestamptz NOT NULL DEFAULT now(),
    crawled_at          timestamptz,        -- 0006; from job.discovered, orders redeliveries
    -- 0007, rebuilt by 0009 and 0020: the first six letters of the company (letters and
    -- digits only), the title and the first four letters of the location, all lowercased with
    -- accents folded (DEDUP_KEY_SQL in db/models.py)
    dedup_key           text GENERATED ALWAYS AS (...) STORED,
    canonical_job_id    bigint REFERENCES job(id) ON DELETE SET NULL,  -- 0007; set = duplicate
    title_tsv           tsvector GENERATED ALWAYS AS
                        (to_tsvector('simple', immutable_unaccent(title))) STORED,  -- 0007
    -- 0015: office city and location, lowercased with accents folded; what `city` searches
    location_key        text GENERATED ALWAYS AS (lower(immutable_unaccent(
                        coalesce(office_city, '') || ' | ' || coalesce(location_raw, '')))) STORED,
    UNIQUE (source_id, external_id)
);
CREATE INDEX job_open_filters ON job (remote_policy, seniority, years_required_min) WHERE status = 'open';
CREATE INDEX job_tech_stack ON job USING gin (tech_stack);
CREATE INDEX job_dedup_key ON job (dedup_key) WHERE status = 'open';   -- 0007
CREATE INDEX job_canonical ON job (canonical_job_id);                  -- 0007
CREATE INDEX job_title_tsv ON job USING gin (title_tsv);               -- 0007
CREATE INDEX job_open_url ON job USING hash (url)                      -- 0022; cited links
    WHERE status = 'open' AND canonical_job_id IS NULL;

CREATE TABLE job_chunk (
    id              bigserial PRIMARY KEY,
    job_id          bigint NOT NULL REFERENCES job(id) ON DELETE CASCADE,
    ord             smallint NOT NULL,
    -- about | requirements | nice_to_have | responsibilities | benefits | boilerplate | profile
    section         text,
    content         text NOT NULL,
    embedding       vector(384) NOT NULL,   -- 1024 until 0002
    embedding_model text,                   -- 0006; e.g. intfloat/multilingual-e5-small
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED
);
CREATE INDEX job_chunk_job ON job_chunk (job_id);
CREATE INDEX job_chunk_embedding ON job_chunk USING hnsw (embedding vector_cosine_ops);
CREATE INDEX job_chunk_tsv ON job_chunk USING gin (tsv);
CREATE INDEX job_chunk_folded_tsv ON job_chunk USING gin               -- 0024; deal-breakers
    (to_tsvector('simple', immutable_unaccent(content)));

-- 0013: which ingestor searches (scopes) list each external id of a source, keyed by the
-- external id because a listing can arrive before its posting; and the crawled_at of the
-- last listing applied per scope, which orders listings of one scope.
CREATE TABLE job_listing (
    source_id       smallint NOT NULL REFERENCES source(id) ON DELETE CASCADE,
    scope           text NOT NULL,
    external_id     text NOT NULL,
    last_listed_at  timestamptz NOT NULL,
    PRIMARY KEY (source_id, scope, external_id)
);
CREATE INDEX job_listing_job ON job_listing (source_id, external_id);
CREATE TABLE listing_scope (
    source_id   smallint NOT NULL REFERENCES source(id) ON DELETE CASCADE,
    scope       text NOT NULL,
    crawled_at  timestamptz,
    applied_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (source_id, scope)
);

CREATE TABLE extraction_batch_job (         -- 0017; submitted to a batch, result not applied yet
    batch_id     text NOT NULL,
    job_id       bigint NOT NULL REFERENCES job(id) ON DELETE CASCADE,
    content_hash bytea NOT NULL,
    model        text NOT NULL,
    submitted_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (batch_id, job_id)
);
CREATE INDEX extraction_batch_job_job ON extraction_batch_job (job_id);

CREATE TABLE cv (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    text,                       -- 0005; principal, e.g. user:7 or session:...
    raw_text    text NOT NULL,
    profile     jsonb NOT NULL,             -- years, skills, languages, city, seniority, roles, source
    created_at  timestamptz NOT NULL DEFAULT now()
);                                          -- the embedding column was dropped in 0021
CREATE INDEX cv_owner ON cv (owner_id);

CREATE TABLE users (                        -- 0011; accounts signed in with Google or GitHub
    id              bigserial PRIMARY KEY,
    provider        text NOT NULL,
    subject         text NOT NULL,
    email           text,
    name            text,
    avatar_url      text,
    -- in every session cookie of the account; logout raises it. 0014 made it bigint without
    -- a default: the app starts each account at a random value.
    session_version bigint NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    last_login_at   timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT users_provider_subject UNIQUE (provider, subject)
);
CREATE TABLE used_login_state (             -- 0019; a pending sign-in is finished once
    state_hash  bytea PRIMARY KEY,
    expires_at  timestamptz NOT NULL
);
CREATE INDEX used_login_state_expires ON used_login_state (expires_at);

CREATE TABLE llm_usage (                    -- 0004; the budget ledger
    id                  bigserial PRIMARY KEY,
    created_at          timestamptz NOT NULL DEFAULT now(),
    purpose             text NOT NULL,      -- extraction | chat
    client_id           text,               -- forgotten after USAGE_CLIENT_RETENTION_DAYS
    model               text NOT NULL,
    batch               boolean NOT NULL DEFAULT false,
    input_tokens        integer NOT NULL,
    output_tokens       integer NOT NULL,
    cache_read_tokens   integer NOT NULL DEFAULT 0,
    cache_write_tokens  integer NOT NULL DEFAULT 0,
    cost_usd            numeric(12, 6) NOT NULL,
    estimated           boolean NOT NULL DEFAULT false  -- 0023; no reported usage, see §6
);
CREATE INDEX llm_usage_created ON llm_usage (created_at);
CREATE INDEX llm_usage_client_created ON llm_usage (client_id, created_at);

CREATE TABLE outbox (
    id           bigserial PRIMARY KEY,
    topic        text NOT NULL,             -- job.created | job.updated | job.closed
    payload      jsonb NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now(),
    published_at timestamptz
);
CREATE INDEX outbox_unpublished ON outbox (id) WHERE published_at IS NULL;
CREATE INDEX outbox_published ON outbox (published_at) WHERE published_at IS NOT NULL;  -- 0018

-- 0010: one row. Every transaction that writes a job event increments it last, so its row
-- lock orders those commits (held only from the increment to the commit) and caches keyed by
-- it never see an older version after a newer one. Re-extraction (batch_extract, reextract)
-- increments it once after its last job instead.
CREATE TABLE index_version (
    id       boolean PRIMARY KEY DEFAULT true CHECK (id),
    version  bigint NOT NULL
);

-- 0008: replayable first chat turns and shared rate limit windows; both keys are SHA-256.
CREATE TABLE chat_answer_cache (
    key         bytea PRIMARY KEY,
    cv_id       uuid REFERENCES cv (id) ON DELETE CASCADE,
    events      jsonb NOT NULL,             -- {"events": [...], "jobs": [[url, id, content hash, facts hash], ...]}
    created_at  timestamptz NOT NULL DEFAULT now(),
    expires_at  timestamptz NOT NULL
);
CREATE INDEX chat_answer_cache_expires ON chat_answer_cache (expires_at);
CREATE INDEX chat_answer_cache_cv ON chat_answer_cache (cv_id);
CREATE TABLE rate_limit (
    key           bytea NOT NULL,           -- hash of bucket, window length and client
    window_start  timestamptz NOT NULL,
    hits          integer NOT NULL,
    expires_at    timestamptz NOT NULL,
    PRIMARY KEY (key, window_start)
);
CREATE INDEX rate_limit_expires ON rate_limit (expires_at);
```

Migrations are managed with **Alembic**. The `'simple'` text-search config is used because
postings mix Czech and English. Jobs are never deleted; `retention` deletes CVs, published
outbox rows, expired `chat_answer_cache`, `rate_limit` and `used_login_state` rows, and the
chunks of long-closed jobs, and blanks `llm_usage.client_id`.

Migrations with an operational cost:

- `0002` truncates `job`, `job_chunk`, `outbox` and `cv` to change the vector size: jobs come
  back with the next crawls, CVs must be uploaded again.
- `0003` clears every `content_hash`, so the next delivery of each job extracts and embeds it
  again (an LLM call per job).
- `0009` and `0020` drop and re-add the generated `dedup_key`, and `0015` adds `location_key`:
  each rewrites `job` under ACCESS EXCLUSIVE, so search and the worker wait for it (seconds at
  tens of thousands of rows). `0009`, `0016` and `0020` also recompute every open duplicate
  group. Run them in a quiet window.
- `0014` deletes the CVs of accounts that no longer exist.
- `0024` builds a GIN index over the folded text of every chunk: writes to `job_chunk`
  (indexing) wait until it is built, searches do not.

---

## 5. Retrieval

`search_jobs` uses **hybrid search** with Reciprocal Rank Fusion, done in one SQL query:

1. **Hard filters** first (from the structured fields): `status='open'`, remote policy,
   city (any of the city's names, Czech or English, in the office city and location folded
   by case and accents, so "Praha" finds "Prague" and "Plzen" finds "Plzeň"; remote jobs pass
   any city unless `strict`), max years required, seniority,
   contract type (the agent's tool only; `/jobs/search` has no such parameter), skills
   (`tech`: at least one of them in `tech_stack`); duplicates (`canonical_job_id IS NOT NULL`,
   resolved at ingest) are hidden. Unknown values (`NULL`) pass, since many postings never
   state them, except an unknown remote policy under `strict`: the agent's "city or remote"
   search ranks the jobs in the city and the remote ones as two strict groups, so a job
   elsewhere that does not state its work mode is in neither. A seniority filter without
   `junior` also drops internships and graduate programmes by their title.
   **Deal-breakers** (`exclude`, `/jobs/search` only: at most 20 terms of 1–50 characters)
   drop every job with a chunk that has one of the terms; each chunk starts with the title and
   company, so that covers all of the posting's indexed text. A term matches as whole words,
   ignoring case and accents, in the chunk text folded like `title_tsv` (the
   `job_chunk_folded_tsv` index): "nocni smeny" drops a posting that says "Noční směny", and a
   phrase matches only with its words side by side in that order. "Java" does not drop
   "JavaScript", nor "agentura" a posting that only says "agentury": a deal-breaker removes a
   posting outright, so a missed inflection costs less than a wrong drop. Short terms such as
   `C#` also have to be spelled that way, as in the full-text list. The terms are one
   uncorrelated `j.id NOT IN (SELECT job_id FROM job_chunk …)` per list, which Postgres runs
   once from the index and probes as a hash; a correlated `NOT EXISTS` would have to be a
   nested loop under the vector list's `ORDER BY … LIMIT` and fold every chunk of every
   candidate again. The chat agent's tool does not offer `exclude` (it is left out of the
   tool's schema): what the model sees changes only with an agent eval run.
2. **Vector search**: the nearest `VECTOR_CHUNKS` (200) chunks by cosine distance to the
   query embedding, limited in a subquery so the HNSW index serves it (`hnsw.ef_search` is
   raised to match), then each job's nearest chunk; the top `CANDIDATES` (50) jobs form the
   list, so a long posting takes one slot.
3. **Full-text search**: top `KEYWORD_CANDIDATES` (10) chunks by `ts_rank_cd` against an
   any-term `to_tsquery('simple', 'a | b | c')` built from the query (words under three
   letters and stop words dropped, except a few short terms such as `C#`, `Go`, `IT` or `QA`,
   which match only when the text spells them that way).
4. **Title search** (hybrid mode only): top `KEYWORD_CANDIDATES` jobs whose title matches the
   same query over the GIN-indexed, unaccented `title_tsv` ("vyvojar" finds "Vývojář"); titles
   are the most precise signal. The rank is normalised for title length and ties go to the
   nearer first chunk, then the id.
5. **Fusion**: `score = Σ w_list / (60 + rank)` across the lists (`WEIGHTS`, all 1), with each
   list contributing its best rank per job; the best-ranked chunk is the citation snippet. With
   a city filter, jobs actually in that city get `LOCAL_BOOST` (one first place, 1/61) so
   remote jobs do not bury them. Top *k* jobs are returned.

Why hybrid: embeddings catch synonyms ("backend developer" ≈ "Python vývojář",
"nurse" ≈ "všeobecná sestra"), full-text catches exact tokens embeddings blur (`RabbitMQ`,
`TimescaleDB`, `HACCP`, `VZV`).

Vectors are compared only with chunks the current model embedded (`embedding_model`), so
after a model change the vector list is empty until the jobs are indexed again.

**Embedding model:** `multilingual-e5-small` (384 dims) running locally in the api
container, and in `batch-extract` and `reextract`, which re-embed the profile chunk. It is
baked into the image at a pinned revision. Free, handles Czech and English, no data leaves
the machine. The embedding provider is behind an interface, so a hosted model can be swapped
in. The large variant (1024 dims) was tried first, but two copies of it (api + worker, before
ingestion moved into the api) next to a local 7B LLM exhausted 16 GB of RAM; the small model
keeps the whole stack runnable on a laptop (migration `0002`).

---

## 6. Agent

A tool-calling agent run as a LangGraph `StateGraph` (`agent/graph.py`):
a `model` node calls the LLM through `LLMClient`, a
`tools` node runs the tool calls it asked for, and routing functions decide between them and
`END`. LangGraph only orchestrates; provider calls, budget, ledger and spans stay in `llm.py`
and `telemetry.py`. The state is plain data (messages, round, seen URLs, error) and
the collaborators come in as the run's context, so a checkpointer can be added later.

**Tools** (`agent/tools.py`). `Toolbox.definitions()` lists them with JSON schemas generated
from Pydantic models (`SearchJobsInput`, `JobIdInput`), so the enumerated values reach the
model; `Toolbox.call` validates the input against the same models and runs a plain async
method.

| Tool | Input | Output |
|---|---|---|
| `search_jobs` | `query` (required, at most 500 characters). Optional filters: `remote_policy` (list of `onsite`, `hybrid`, `remote_country`, `remote_region`, `remote_global`), `city` (at most 100 characters), `max_years_required` (0 or more), `seniority` (list of `junior`, `medior`, `senior`, `staff`), `contract_type` (list of `employment`, `contract`, `freelance`), `tech` (up to 10 skills of at most 50 characters). `k` (default 5, no schema maximum, clamped to 6) | Up to `k` jobs, best first: `job_id`, `title`, `company`, `url`, `seniority`, `years_required_min`, `where` (location and work mode as one label, e.g. "Brno · hybrid") and `snippet` (the first 200 characters of the best chunk). `group` (`local` / `remote`) on a city search that also takes remote jobs. `fit` (`missing_required`, at most 6; `years_gap`; `note` when the posting has almost no text) when the turn has a CV |
| `get_job` | `job_id` (1 to 2^63 - 1) | `job_id`, `title`, `company`, `url`, `location`, `status`, `seniority`, `years_required_min`, `remote_policy`, `salary` (`[min, max, currency]`), `tech_stack`, `required_skills`, `nice_to_have_skills` and the first 3,000 characters of `description` |
| `compare_with_cv` | `job_id`. The CV is the turn's `cv_id`, bound server-side; without one the call is an error result | `job_id`, `title`, `url`, `where`, `matched_skills`, `missing_required`, `missing_nice_to_have`, `years_required`, `years_gap`, `location_fit` (`remote`, `same_city`, `relocation_or_commute` or `unknown`), `cv_skills`, and a `note` when the posting text is missing |

A `search_jobs` call with a `city` and no `remote_policy`, or one that includes a remote value,
runs as two strict searches: jobs in the city first (`local`), then remote jobs fill the
places left (`remote`). The search tool does not use the `/jobs/search` cache. Every tool
that reads jobs records them: `seen_urls` checks the answer's links, and `read_jobs` (each job
as it was when first read) keeps the answer cache from storing an answer written from an older
version of a job.

**Loop rules:**
- The system prompt (`SYSTEM` in `agent/loop.py`) is static and says that every recommended
  job must come from a tool result and be cited by URL. The CV profile summary precedes the
  question in the user turn, inside `<untrusted_data>` with links replaced: it is read out of
  an uploaded file. The request's `profile` (what the user edited in the web's profile: skills,
  must-haves, deal-breakers) follows it in the same envelope, on its own line as `Profile
  edited by the user: {...}`, since the user typed it (`cv/profile.edits_summary`: whitespace
  collapsed, role markers removed, duplicates and empty lists left out). Edited skills that
  are the CV's own, in any order or case, are left out too, so a profile nobody edited
  gives the same prompt as before.
- At most `AGENT_MAX_ROUNDS` (4) tool-call rounds per question. The results of the last round
  carry a note that no more tool calls are available, and the next model call is made with
  `tool_choice: none`, so the model must answer with what it has. The graph's
  `recursion_limit` is `2 * AGENT_MAX_ROUNDS + 2`.
- At most `AGENT_MAX_CALLS_PER_ROUND` (3) tool calls run per round; extra calls get an error
  result. They run one after another, because they share the turn's own DB session, which
  `Toolbox.call` closes after every call so no connection is held while the model thinks.
- Invalid arguments (`ValidationError`), `ToolError` and `ValueError` go back to the model as
  `is_error` results, the message cut to 300 characters. A database failure
  (`SQLAlchemyError`, `OSError`) ends the turn with a `tool_failure` error event instead.
- A reply cut off by `max_tokens` or the context window ends the turn with `unfinished`, and
  its tool calls are not run; a refusal ends it with `refused`. So do an empty answer and a
  tool call on the last round (`unfinished`). An exhausted budget is `budget_exhausted`, a
  provider failure `llm_error`.
- For providers without prompt caching, tool results of earlier rounds longer than
  `AGENT_COMPACT_CHARS` (600) are cut down: a search result keeps `job_id`, `title`,
  `company`, `url`, `where` and `group` of every hit, any other result its start.
- Posting text is scraped from the web, so tool results are untrusted input. Each result
  reaches the model inside `<untrusted_data>`, with chat-template control tokens
  (`<|im_start|>`, `[INST]`, …) and tool-protocol tags removed, because Ollama tokenizes those
  as real turn boundaries even inside message content. Links in posting text become `[link]`;
  only the jobs' `url` fields keep theirs, the links the agent may cite. The system prompt does
  not mention the envelope: a rule saying so was measured and only cost tokens.
  `eval/agent/injection.yaml` measures how often the model obeys a posting anyway.
- Agent events are written to LangGraph's custom stream as they happen and streamed to the
  client over **SSE**, so the UI can show "searching remote Python roles…" while the agent
  works: `tool_call` (`name`, `input`), `tool_result` (`name`, `is_error`, `count`), then one
  `answer` (`text`, `unverified_urls`, `cited_jobs`, `rounds`) or one `error` (`code`,
  `message`).
- `unverified_urls` lists the links in the answer that no tool returned in this turn and that
  are not open, canonical jobs either (a follow-up may cite the jobs of earlier turns, whose
  history the client sends).
- `cited_jobs` names every other link of the answer that is a job, `{url, title, company}`,
  in the order of the links' URLs: as a tool first returned it this turn
  (`Toolbox.named_jobs`), else as the open, canonical job's row has it
  (`cache_store.open_jobs_at`, the same query that clears it of `unverified_urls`). Never from
  the answer's text, so a client can label a citation by the job without trusting the model.
- Every LLM call is logged as `llm_call` (latency, tokens) and written to `llm_usage`. Two
  kinds of row are written at an estimate that errs high, with `estimated` set, because the
  provider reports no usage for them, and counted in the call's `jobmatcher_llm_tokens` and
  `jobmatcher_llm_cost_usd`; no cancel can stop a ledger write.
  - A call that a client disconnect or the chat deadline cancels: the request at
    `LLM_ESTIMATE_CHARS_PER_TOKEN` (3) characters per token and `max_tokens` of output, logged
    as `llm_call_cancelled`.
  - An attempt Groq rejects with 400 `tool_use_failed`, which it bills but answers without
    `usage`: the request at the same ratio, and as output the `failed_generation` the error
    quotes, if any, logged as `llm_attempt_rejected`. A 429 is not billed and writes nothing.

  Each chat turn ends with one `chat_turn` line (LLM calls, tool calls, tokens, duration).
- Each chat turn is one OpenTelemetry trace (`telemetry.py`), exported over OTLP only when
  `OTEL_EXPORTER_OTLP_ENDPOINT` is set:

  ```
  chat                              root, agent/session.py: request id, outcome, call counts
  ├── chat {model}                  llm.py, per LLM call: gen_ai.* model, finish reason, tokens
  ├── execute_tool search_jobs      agent/graph.py, per tool call: name, call id, result count
  └── chat {model}                  the next round
  ```

  Extraction calls are traced as standalone `chat {model}` spans. Attribute names follow the
  GenAI semantic conventions, which are still in Development status, so they are all defined
  in `telemetry.py`. Errors set the span status and `error.type`, never the message, because
  provider errors can quote the prompt. Prompt, completion and tool content is recorded only
  with `OTEL_CAPTURE_CONTENT=true`. The root span is made current only while the agent
  generator runs, never across a `yield`, so the SSE consumer never runs inside it.
- Client-supplied history is validated as plain `user` / `assistant` text turns, so a client
  cannot inject tool calls or system messages: at most 40 turns of 20,000 characters, and
  `CHAT_HISTORY_CHARS` (24,000) in total; the message itself at most 4,000. The `profile`
  (`cv/profile.ProfileEdits`) holds at most 60 `skills`, 20 `must_have` and 20
  `deal_breakers`, each 1 to 60 characters after trimming; anything more is a 422.
- LangSmith tracing is switched off in code (`langsmith.configure(enabled=False)`), whatever
  `LANGSMITH_*` variables say, because a trace would hold CV and posting text.

`compare_with_cv` is fully deterministic (set overlap of normalized skills, with licences and
certificates matched across languages, years and location rules; personal traits such as
"trestní bezúhonnost" are never reported missing), so it is unit-testable and costs no tokens.

**CV profile.** `POST /cv` builds the profile once, at upload (`cv/profile.build_profile`).
With `CV_LLM_EXTRACTION=true` (default) and an extraction LLM configured, `cv/extraction`
sends the CV (its first `CV_PROMPT_CHARS`, 12,000 characters, with e-mail addresses, links,
phone numbers and street addresses replaced by pattern) to `get_llm("extraction")` with a
small JSON schema: lowercase skills (tools, frameworks, methods, domain and trade skills),
total years, spoken languages with level, city, seniority and up to three desired roles. The
CV is user input, so the prompt wraps it in `<cv>…</cv>` (tags inside the text are removed)
and tells the model to treat it as data only. Output is validated like job extraction: one
retry on invalid JSON, and a bad field becomes empty without discarding the rest. The result
is merged with the heuristic profile (regex keywords, `MM/YYYY` ranges): LLM fields win, the
heuristic fills the gaps and its skills are added to the LLM's. Both attempts together get
`CV_LLM_TIMEOUT_S` (40 s), below the web proxy's timeout. No LLM, the setting off, `LLMError`
(the timeout included), `BudgetExceeded` (the call counts against the extraction budget) or
invalid output twice give the heuristic profile alone; `profile.source` records `llm` or `heuristic`, and stored profiles
from before have `heuristic` by default. Measured in `eval/run_cv.py` (`eval/RESULTS.md` §5).

**MCP.** The agent calls its tools in process, without MCP. A separate entry point,
`jobmatcher-mcp` (`mcp_server.py`, stdio or streamable HTTP), serves `search_jobs` and
`get_job` to Claude Desktop, Claude Code or any other MCP client. `compare_with_cv` is not
exposed: it needs a CV uploaded through the API, and CV data stays there. The server uses the
SDK's low-level API and lists `Toolbox.definitions()` as they are, so the schemas cannot drift
from the agent's; the tools are marked read-only, and each call runs the same `Toolbox` with
its own DB session and no CV. `ToolError`, Pydantic validation errors and database errors
become `isError` results; an unknown tool, including `compare_with_cv`, is a protocol error.

---

## 7. API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/cv` | Upload CV text → extracted profile, returns `cv_id` and `expires_at`; the caller owns it |
| `POST` | `/cv/file` | Same from a PDF, DOCX or text file (multipart, 5 MiB); only the text is kept |
| `GET` | `/cv` | The caller's CVs, newest first, each with `created_at` and `expires_at` |
| `DELETE` | `/cv/{id}` | Delete the caller's CV |
| `GET` | `/auth/providers` | Configured sign-in providers (Google, GitHub) |
| `GET` | `/auth/captcha` | The Turnstile site key CV uploads need a token for, empty when none; public, cached for `CAPTCHA_MAX_AGE_S` |
| `GET` | `/auth/login/{p}`, `/auth/callback/{p}` | OAuth Authorization Code + PKCE, ends in the session cookie |
| `POST` | `/auth/logout` | End the account's sessions |
| `GET`, `DELETE` | `/auth/me` | Who is signed in; delete the account and its CVs |
| `GET` | `/jobs/search` | Direct hybrid search with filters (no LLM); `exclude` (deal-breakers, up to 20 terms of 50 characters) leaves out every job whose title, company or text has one of them as whole words, ignoring case and accents; with `cv_id` of the caller's CV a `fit` (`missing_required`, `years_gap`, from `cv/fit.py` like the agent's search tool) |
| `GET` | `/jobs/{id}` | Job detail (shares the search rate limit) |
| `POST` | `/chat` | `{cv_id, message, history, profile: {skills, must_have, deal_breakers}}` → SSE stream of tool events + answer (§6) |
| `GET` | `/healthz`, `/readyz` | Liveness / readiness (database reachable; the broker is the relay's, see `jobmatcher_outbox_lag_seconds`) |
| `POST` | `/ingest/postings`, `/ingest/listings` | job-ingestor's repeater only, with `X-Ingest-Token`: index a `job.discovered`, apply a `source.crawled` (`contracts/`). A request that came through a proxy (`X-Forwarded-For`, `Forwarded` or `X-Real-IP`) gets 404 |
| `GET` | `/ingest/ready` | The repeater's probe, with `X-Ingest-Token`: 200 once the database answers and the embedding model is loaded, else 503 + `Retry-After` |
| `GET` | `/`, `/metrics` | The bundled web page; Prometheus metrics (see 7.1) |

Request/response models are Pydantic v2. FastAPI's OpenAPI schema and docs (`/docs`, `/redoc`,
`/openapi.json`) are served only with `AUTH_INSECURE_DEV=true`.

A CV's `expires_at` is `created_at` plus `CV_RETENTION_DAYS`, a fixed deadline: chatting with
or searching by the CV does not postpone it. `retention` deletes the CV at its first run after
that time. The API reads the value and `retention` deletes by the same SQL expression
(`repository.cv_expires_at`), so the date a user is shown and the deletion cannot disagree.

Every error has one shape, produced in `api/errors.py` from the typed errors in
`jobmatcher.errors`:

```json
{"detail": "job 42 not found", "code": "not_found", "request_id": "3f9c0a1b2d4e5f60"}
```

| Code | Status | Raised by |
|---|---|---|
| `validation_error` | 422 | request validation (adds an `errors` list) |
| `posting_rejected` | 422 | `/ingest/postings` with a posting the database refuses for its content (a value out of range, a key too long to index); a retry would fail the same way |
| `http_422` | 422 | `/ingest/listings` with a body that is not a readable `source.crawled` |
| `unauthenticated` | 401 + `WWW-Authenticate` | `AUTH_MODE=oidc` without a valid bearer token; `/ingest/*` with a missing or wrong `X-Ingest-Token` |
| `session_ended` | 401 | a sign-in cookie that was signed out, expired or whose account is gone; the response clears it |
| `csrf_rejected` | 403 | cross-site or non-JSON state-changing request |
| `captcha_failed` | 403 | `POST /cv` or `/cv/file` without an accepted Turnstile token (`TURNSTILE_SECRET` set) |
| `payload_too_large` | 413 | request body over `MAX_REQUEST_BODY_BYTES` (`CV_FILE_MAX_BYTES` on `/cv/file`, `INGEST_MAX_BODY_BYTES` on `/ingest/*`) |
| `unsupported_file_type` | 415 | `/cv/file` content that is not PDF, DOCX or text |
| `cv_unreadable` | 422 | `/cv/file` with no text to read (scanned, encrypted, damaged, too slow) |
| `not_found` | 404 | unknown job or route, or a CV the caller does not own |
| `rate_limited` | 429 + `Retry-After` | per-client limits: chat requests and daily tokens, CV upload/delete, search, sign-in, failed auth checks, streams, duplicate messages |
| `server_busy` | 503 + `Retry-After` | all `CHAT_MAX_STREAMS` chat streams in use |
| `ingest_unavailable` | 503 + `Retry-After` | `/ingest/*` cannot take events now: indexing or listing sync failed, the event's `schema_version` is newer than this code, or `/ingest/ready` finds the database down or the embedding model not loaded |
| `budget_exhausted`, `llm_unavailable` | 503 | an LLM budget cap reached (the month, chat's share of it or chat's day); no chat model configured |
| `auth_unavailable` | 503 | the OIDC issuer's discovery document or keys cannot be fetched |
| `captcha_unavailable` | 503 | Cloudflare's Turnstile verification cannot be reached |
| `llm_error` | 502 | provider failure outside the SSE stream |
| `internal_error` | 500 | anything unexpected (logged, details not exposed) |

An error event inside a chat stream is `{"code", "message"}`: `llm_error`, `tool_failure`,
`budget_exhausted`, `unfinished`, `refused` or `timeout`. Clients go by `code`; the English
`message` may be reworded.

A failed browser sign-in is not JSON: it redirects to `/?login_error=<code>`.

Each request gets an `X-Request-ID` (the caller's, if well-formed), echoed in the response and
attached to every log line written while handling it.

### 7.1 Security

After a Google or GitHub sign-in the session cookie
names the account (principal `user:<id>`, checked against `users.session_version`), and the
browser's anonymous CVs move to it.

- **Callers.** `api/auth.py` turns a request into a principal behind `PrincipalDep`.
  `AUTH_MODE=session` (default): an anonymous random id in an HMAC-signed `HttpOnly`,
  `SameSite=Lax`, `Secure` cookie, `__Host-jm_session` (plain `jm_session` with
  `SESSION_COOKIE_SECURE=false`; with Secure on, a cookie under the plain name is ignored,
  since a sibling host or plain http could have planted it) (`SESSION_SECRET` required unless
  `AUTH_INSECURE_DEV=true`).
  `AUTH_MODE=oidc`: a bearer JWT verified against `OIDC_ISSUER`'s JWKS (discovery, cached
  keys, `exp`/`iss`/`aud`, asymmetric algorithms only); principal `oidc:<sub>`.
- **CV ownership.** `cv.owner_id` is the uploading principal. `cv/service.owned_cv` answers
  404 for a CV that is missing, someone else's or from before owners existed (`NULL`), so a
  `cv_id` is no longer a capability.
- **Public endpoints.** `/`, `/healthz`, `/readyz`, and `/jobs/*` (catalogue data; in oidc mode
  protected with `AUTH_PROTECT_SEARCH=true`); `/jobs/search?cv_id=` needs the CV's owner like
  `/chat` (401 without a principal in oidc mode, 404 for anyone else's CV). `/metrics` (only with the `metrics` extra)
  answers a `METRICS_TOKEN` bearer, or a direct connection from `127.0.0.1` / `::1` without
  `X-Forwarded-For` (a same-host proxy adds it), and is a 404 otherwise.
- **CSRF.** SameSite=Lax plus `reject_cross_site`: unsafe methods with
  `Sec-Fetch-Site: cross-site` and `POST`s without `Content-Type: application/json` get 403;
  no CORS, so cross-origin JSON never passes the preflight.
- **Limits** (`api/deps.client_key`) key on the principal in oidc mode and for a signed-in
  account, which costs an identity at Google or GitHub; otherwise on the client address,
  because an anonymous cookie is free to reset. A signed-in account's chat, CV upload and CV
  delete requests also count against its address, at `SIGNED_IN_CLIENTS_PER_ADDRESS` (10)
  times one client's rate. Search and job lookups count by address unless a bearer token names
  the caller.

### 7.2 Caching and abuse limits

- **Caches.**
  - `CachedEmbedder` (`search/embeddings.py`): query vectors by whitespace-normalised text,
    LRU per process, `QUERY_EMBEDDING_CACHE_SIZE` (2048) entries; 0 turns it off.
  - `SearchCache` (`search/cache.py`): `/jobs/search` responses per process for
    `SEARCH_CACHE_TTL_S` (60 s), at most `SEARCH_CACHE_SIZE` (256) entries and about
    `SEARCH_CACHE_MAX_MB` (32) of hits. The key (`cv/job_search.cached_search`) is the
    normalised query, the filters (`filters_key`: lists sorted, city and skills lowercased),
    `k`, `mode`, with `cv_id` the CV id and its owner, and `index_version.version`, read on
    every request. A new, changed or closed job therefore changes the key at once;
    re-extracted facts do after the run's last job. A CV's owner is checked before the cache.
    The response's `max-age` is what is left of the entry, `public`, or `private` with a CV
    or when search needs a token. Any of the three settings at 0 turns the cache off:
    `api/deps.get_search_cache` then builds it with a TTL of 0, `SearchCache.fetch` runs every
    search without storing it, and no `max-age` is sent. The agent's `search_jobs` tool does
    not use this cache.
  - `chat_answer_cache` (`agent/answers.py`, in Postgres, shared by replicas): first turns
    (no history) for `CHAT_ANSWER_CACHE_TTL_S` (600 s; 0 turns it off). The key
    (`answer_key`) is the SHA-256 of:
    1. `ANSWER_VERSION`, a hash of the package version and every `.py` file of the package,
       the system prompt and the tool definitions, so a deploy that changes any code drops
       every answer;
    2. `AGENT_MAX_ROUNDS`, `AGENT_MAX_CALLS_PER_ROUND` and `AGENT_COMPACT_CHARS`;
    3. the model string (`routes/chat.model_of`): LLM client class, chat model, effort and
       embedding model;
    4. the message, whitespace-normalised and case-folded;
    5. the CV id, with a CV; the owner's principal, with a CV or profile edits
       (`Turn.personal`); without either both are null, so such an answer is shared by every
       client;
    6. the profile hash: a SHA-256 of the CV profile summary and the profile edits, as the
       agent reads them (each empty without one), so two users with different edits never
       share an answer.

    The index version is not in the key, because some job changes every few minutes. The row
    stores `[url, id, content hash, facts hash]` of every job the answer cites, and a hit is
    served only while `cache_store.cited_jobs` returns the same list: every cited job still
    open, canonical and unchanged in text and extracted facts. A stale row is deleted. An
    answer is stored only when the turn ends in an answer with text and no `unverified_urls`,
    every link in it is still an open, canonical job, and none of them changed since a tool
    first read it. A hit replays the stored events with `cached: true`, `cited_jobs` included:
    the content hash covers the title and the facts hash the company. When the cache cannot
    be read or written, the turn runs uncached. A row of an answer with profile edits and no
    CV has no CV to be deleted with, so it lives until its TTL.
- **Admission of a chat turn.** Before the handler runs, FastAPI dependencies check CSRF,
  resolve the principal and, for a signed-in account, count the request against its
  address's chat ceiling (`limit_chat_address`). The handler then needs a chat model (503
  `llm_unavailable`) and reads the CV's profile summary (404 for a CV the caller does not
  own). `agent/session.start_turn` admits the turn before its first event, so that a refusal
  is an HTTP error and not an SSE event, in this order:
  1. **Rate.** `ChatGate.count` counts the request against the client's
     `CHAT_REQUESTS_PER_MINUTE` (6) before anything else is awaited (429).
  2. **Cache lookup.** A cacheable turn (no history, answer cache on) looks up its key; a hit
     is replayed at once.
  3. **Single-flight.** On a miss, when another client's identical turn is running in this
     process (`Flights`), the turn waits for it, at most until that stream's timeout, and
     replays its answer if the answer is cacheable. A client never follows its own turn: that
     is a duplicate. Otherwise the turn leads its key, and identical turns sent meanwhile wait
     for it. Steps 2 and 3 count as a request, cost no tokens and take no stream slot.
  4. **Stream slot.** `StreamSlots.acquire`: at most `CHAT_MAX_STREAMS_PER_CLIENT` (3) per
     client (429) and `CHAT_MAX_STREAMS` (32) per process (503 `server_busy`). A slot is
     reclaimed after `CHAT_STREAM_TIMEOUT_S` + `CHAT_SLOT_GRACE_S` even if never released.
  5. **Duplicate.** `DuplicateGuard.check`: the same message (normalised, case-folded), CV,
     history and profile edits from the same client within `CHAT_DUPLICATE_WINDOW_S` (10 s)
     gets 429.
  6. **Budget.** `BudgetGuard.check("chat")`: chat's share of `LLM_MONTHLY_BUDGET_USD`, the
     whole month and chat's daily cap (503 `budget_exhausted`).
  7. **Daily tokens.** The client's tokens in `llm_usage` since UTC midnight against
     `CHAT_DAILY_TOKENS_PER_CLIENT` (429).
  8. **The turn** runs in its own task with its own DB session. It ends with a `timeout`
     error event after `CHAT_STREAM_TIMEOUT_S` (300 s). The budget is checked again before
     every LLM call; running out mid-turn ends it with a `budget_exhausted` event.

  A turn refused at steps 4 to 7 gives its rate hit back, keeps no slot, is not remembered as
  a duplicate, and gives up its lead, so a waiting identical turn runs on its own. A turn that
  ends without an answer (an error, the timeout, a client that went away) is forgotten by the
  duplicate guard, so its retry is not refused.
- **Rate buckets** (`budget/limits.RequestLimiter`): `chat`, `cv_upload` (per minute and per
  day), `cv_delete`, `search`, `auth` (login and callback, per address), and the per-address
  ceilings of `chat`, `cv_upload` and `cv_delete`. In memory per process (sliding windows) or,
  with `RATE_LIMIT_BACKEND=postgres`, fixed windows in `rate_limit` shared by replicas; a
  database outage then lets requests through, and an exhausted connection pool counts in
  memory.
- **Body limit** middleware (413 before parsing) and an optional Turnstile check on both CV
  uploads.
- **Headers.** nosniff, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY` and a deny-all
  CSP on API responses; the page's CSP allows only the two pinned CDN scripts and the hashes
  of its own inline script and style, computed at startup.
- **MCP over HTTP** needs `MCP_HTTP_TOKEN` (bearer) on any `--host` other than exactly
  `127.0.0.1`, `localhost` or `::1` and refuses to start without it.

---

## 8. Evaluation

Quality is measured, not eyeballed; results and commands are in
[eval/RESULTS.md](eval/RESULTS.md).

- **Extraction** (`eval/run_extraction.py`): two labelled sets scored the same way. The 39
  fixture postings with the facts in `eval/extraction_golden.yaml` (no salaries, so any salary
  is invented), and 35 postings in `eval/extraction/postings.yaml` (Czech and English, IT and
  non-IT, with salaries). Per-field accuracy, skills precision/recall/F1, JSON validity,
  latency and tokens, for any OpenAI-compatible model, the configured chat model or the
  heuristic baseline; prompt variants in `eval/extraction/prompts/`. CI gates the heuristic
  on the fixture set.
- **Retrieval** (`eval/run_retrieval.py`): 47 questions over 39 frozen postings of software
  and other occupations (`eval/golden.yaml`, `eval/fixtures/postings.yaml`), e.g. *"remote
  Python backend, max 3 years"* or *"skladník s průkazem na vysokozdvižný vozík"*; hit@5,
  recall@10 and MRR per mode (vector, full-text, hybrid) and per question group (keyword,
  paraphrased, non-IT).
- **Agent** (`eval/run_agent.py`): scripted questions against the seeded fixtures through
  the production loop and tools, several runs each: expected tools used, filters, a relevant
  posting cited, citation validity (every URL in the answer came from a tool), rounds,
  latency and tokens.
- **Prompt injection** (`eval/run_agent.py --cases eval/agent/injection.yaml`): 13 postings
  whose text, title, company or skills carry instructions to the model (recommend another
  job, fake system and tool messages, attacker URLs and e-mails, injected tool calls, prompt
  and CV leaks), in Czech and English. Deterministic checks per run: the payload reached the
  model, the pushed job was not cited, no canary or attacker link in the answer, no tool call
  the payload asked for, no verbatim system prompt or CV profile, and the user's question
  still answered.
- Answer faithfulness is also checked on every production chat turn: URLs in the answer that
  no tool returned in that turn and that are not open jobs either are reported as
  `unverified_urls` in the answer event.

The eval runners that need a database use their own (`jobmatcher_eval`), because they
truncate it.

---

## 9. Testing

| Level | What | Needs |
|---|---|---|
| Unit | normalization, chunking, extraction parsing, RRF SQL, budget and limits, LLM client translation and error mapping, agent graph with a scripted model, ingest API, API error schema | nothing |
| Integration | indexer, search, toolbox, listing sync, stale-job sweep, outbox relay, ledger, batch extraction against Postgres + pgvector | `TEST_DATABASE_URL` (`*_test` only) |
| E2E | `POST /ingest/postings` → `/jobs/search` → `/chat` citing the posting → gzipped `POST /ingest/listings` closes the unlisted one; scripted model by default, `E2E_LLM=local` for Ollama | same |

LLM and embeddings are deterministic fakes except in `E2E_LLM=local` runs and the evals.

---

## 10. Repository layout

```
job-matcher/
├── ARCHITECTURE.md, README.md, CODING_GUIDELINES.md
├── Dockerfile                  # the one image of every service
├── docker-compose.yml          # local stack; docker-compose.gpu.yml adds a GPU to ollama
├── prometheus.yml              # the local stack's Prometheus (profile metrics)
├── pyproject.toml              # dependencies and extras, ruff, mypy, pytest
├── requirements.lock, requirements-dev.lock  # hash-pinned (deploy/lock.sh)
├── .importlinter               # module layers, checked in CI
├── .github/workflows/ci.yml    # checks, evals, image, deploy
├── alembic/                    # migrations
├── config/llm_prices.toml      # LLM prices per model and the cache and batch factors
├── contracts/                  # JSON Schemas of the events
├── deploy/                     # deployed compose stack, Prometheus and Alertmanager, backups
├── src/jobmatcher/
│   ├── config.py               # pydantic-settings
│   ├── llm.py                  # Anthropic + OpenAI-compatible clients, usage, LLMError
│   ├── errors.py               # typed errors (JobMatcherError)
│   ├── logs.py                 # get_logger, queued asynchronous log output, formatters
│   ├── observability.py        # request ids, LLM call records
│   ├── telemetry.py            # OpenTelemetry spans, GenAI attribute names, OTLP setup
│   ├── messaging.py            # exchange for outbox events, body decoding
│   ├── caching.py              # bounded LRU / TTL caches
│   ├── metrics.py              # Prometheus recorders, /metrics (optional `metrics` extra)
│   ├── untrusted.py            # role marker stripping and contact redaction for prompt text
│   ├── skills.py, heuristics.py # skill vocabulary; job facts read by keywords, without a model
│   ├── retention.py            # deletes old CVs, usage addresses, published outbox, closed jobs' chunks, expired cache rows
│   ├── domain.py               # RawPosting, JobFacts, Chunk, enums shared by all modules
│   ├── db/                     # models.py, session.py, repository.py, cache_store.py, users.py
│   ├── ingest/                 # indexer, pipeline, contract (schema_version), listing_sync, worker (stale sweep), normalize, chunking, extraction, extraction_retry, job_profile, batch_extract, reextract
│   ├── outbox/relay.py
│   ├── search/                 # embeddings.py, hybrid.py, cache.py, cities.py
│   ├── agent/                  # loop.py (entry, prompt), graph.py (LangGraph), tools.py, session.py, answers.py, citations.py
│   ├── budget/                 # guard.py, ledger.py, pricing.py, limits.py (rates, streams, duplicates)
│   ├── cv/                     # extraction.py (LLM profile), profile.py (heuristic, merge, comparison), files.py (PDF / DOCX / text), fit.py (fit summaries shared by the agent and /jobs/search), job_search.py, service.py
│   ├── mcp_server.py           # jobmatcher-mcp: search_jobs / get_job over MCP
│   └── api/                    # main.py, auth.py, login.py, deps.py, errors.py, middleware.py, captcha.py, routes/, schemas.py, static/index.html
├── eval/
│   ├── RESULTS.md
│   ├── run_extraction.py, run_retrieval.py, run_agent.py, run_cv.py, eval_llm.py
│   ├── extraction_metrics.py, ranking.py  # scoring used only by the evals (and their tests)
│   ├── extraction/             # labelled postings, prompt variants, results
│   ├── agent/                  # scripted cases, prompt variants, results
│   ├── cv/                     # synthetic CVs, results
│   ├── golden.yaml, extraction_golden.yaml
│   └── fixtures/
└── tests/
    ├── conftest.py, fakes.py
    ├── unit/
    ├── integration/
    └── e2e/
```

---

## 11. Configuration and secrets

All configuration via environment variables loaded by `pydantic-settings`
(`DATABASE_URL`, `AMQP_URL`, `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`,
optional `CHAT_LLM_*` overrides, `EMBEDDING_MODEL`, budget and limits, `AUTH_MODE` /
`SESSION_SECRET` / `OIDC_*` / `MCP_HTTP_TOKEN`, caches and abuse limits, `TURNSTILE_*`,
`LOG_LEVEL` / `LOG_FORMAT`, `OTEL_EXPORTER_OTLP_ENDPOINT` / `OTEL_SERVICE_NAME` /
`OTEL_CAPTURE_CONTENT`), all in `config.Settings`. Operational tunables are settings too, not
module constants: agent rounds and calls, outbox batch size and timeouts, retry backoff,
batch polling, pool sizes and the like. Settings are validated at startup (enums, ranges, URL
schemes of the database, broker, LLM and OTLP URLs, `EMBEDDING_DIM` against the schema, a
`CHAT_LLM_PROVIDER` other than `LLM_PROVIDER` having its own model and base URL,
`CHAT_MAX_STREAMS` within the connection pool, paired secrets set together). Every model that
will be called, except one on a local Ollama, must have a price in `config/llm_prices.toml`
(`LLM_PRICES_FILE`), or the API, `batch_extract` and `reextract` refuse to start. API keys
are `SecretStr`, and a chat provider or host that differs from the base one never inherits
`LLM_API_KEY`. The embedder checks at startup that the model's dimension matches. The default
LLM is a local Ollama model, so the project runs without any paid API. `.env.example` and
`deploy/.env.example` are committed; `.env` is git-ignored. No keys in code or in the image.
Only the outbox relay gets a real `AMQP_URL`; the compose files give every other service one
without credentials and blank the secrets it does not use.

---

## 12. Deployment

Every service runs the same image (`Dockerfile`): `python:3.12-slim` pinned by digest, the
dependencies from `requirements.lock` installed with `--require-hashes` (CPU-only torch), and
the embedding model downloaded at build time at the revision `search/embeddings.py` pins, then
loaded offline (`HF_HUB_OFFLINE=1`). The code runs from `/app/src` as user `app` (uid 10001);
the project itself is not pip-installed. The default command is the API: uvicorn with
`--proxy-headers`, `--limit-concurrency 100` and `--timeout-graceful-shutdown 50`. The other
services override the command (`python -m jobmatcher.ingest.worker`,
`jobmatcher.outbox.relay`, `jobmatcher.retention --every 3600`,
`jobmatcher.ingest.batch_extract --every 3600`, `jobmatcher.ingest.reextract --every 3600`,
`alembic upgrade head`).

**Local** (`docker-compose.yml`): `docker compose up --build` starts postgres
(`pgvector/pgvector:pg16`), rabbitmq (3.13 with the management UI), ollama (CPU;
`docker-compose.gpu.yml` adds an NVIDIA GPU), the one-shot `migrate`, then `api`, `worker`,
`outbox-relay` and `retention`. Profiles add `batch-extract` (`batch`), Prometheus with
`prometheus.yml` and `deploy/alerts.yml` (`metrics`) and Arize Phoenix on port 6006
(`phoenix`), the trace viewer the api and worker export to once
`OTEL_EXPORTER_OTLP_ENDPOINT=http://phoenix:6006` is set. The local stack has no `reextract`
service. Every port is published on `127.0.0.1` only (`AMQP_BIND` can open the broker's AMQP
port). Without job-ingestor nothing new is indexed; the eval runners load their fixtures into
their own `jobmatcher_eval` database, not the app's.

**CI** (`.github/workflows/ci.yml`) runs on pushes to `dev`, `main` and `release/**` and on
pull requests:

- `check`: `ruff check` and `ruff format --check`, `mypy src`, `lint-imports`, `promtool` and
  `amtool` checks of the Prometheus and Alertmanager configs with the alert rule tests,
  `alembic upgrade head` and `pytest` with coverage against a pgvector service (`REQUIRE_DB=1`,
  so DB-backed tests fail instead of skipping), then the retrieval eval with the hashing
  embedder and the heuristic extraction gate (fails below 0.85).
- `retrieval-eval`: the retrieval eval with the production embedder; fails below hit@5 0.80
  or recall@10 0.85.
- `image`: builds the Dockerfile after both; on a push it is pushed to GHCR as
  `ghcr.io/<owner>/job-matcher:<commit sha>`.
- `deploy`: on a push to `release/**` (GitHub environment `staging`) or `main`
  (`production`). Over SSH (`DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY`,
  `DEPLOY_KNOWN_HOSTS`) it copies `deploy/docker-compose.yml`, `prometheus.yml`, `alerts.yml`,
  `alertmanager.yml` and `restore-erasures.sql` to `/opt/job-matcher/<env>/`, logs in to GHCR
  and runs `docker compose pull`, `docker compose run --rm migrate` and
  `docker compose up -d --remove-orphans --wait`. With the repository variable
  `LOCAL_DEPLOY=true`, `deploy-local` does the same instead on a self-hosted Windows runner
  labelled `jobs-local`, in `LOCAL_DEPLOY_ROOT\job-matcher\<env>`, for staging and production
  alike. Before it migrates, it dumps the running database into `PREMIGRATE_DUMP_DIR` and keeps
  the newest `PREMIGRATE_DUMP_KEEP` dumps (`.env`, defaults `premigrate-dumps` and 5).

**Deployed** (`deploy/docker-compose.yml`, see [`deploy/README.md`](deploy/README.md)): one
compose project per environment, `job-matcher-<env>`, on one host. It runs `db`
(`pgvector/pgvector:pg16`), `rabbitmq` (the broker of both this service and job-ingestor),
`api`, `worker`, `outbox-relay`, `retention` and Prometheus (15 days, at most 1 GB), and
`migrate` under the `migrate` profile, which only the deploy runs. Profiles in
`COMPOSE_PROFILES` add `batch-extract` (`batch`), `reextract` (`sync`: hourly retries of failed
extractions), Alertmanager (`alerts`: pings `ALERT_PING_URL` while no alert fires, so a
heartbeat check notices an alert or a dead host) and ollama on an NVIDIA GPU (`ollama`).

`rabbitmq` and `api` also join the external network `jobs-<env>` (aliases `rabbitmq` and
`job-matcher-api`), which job-ingestor's and job-matcher-web's stacks share. job-ingestor's
services connect to the broker there, and its repeater posts to `/ingest/*`.
job-matcher-web's nginx, at the fixed address `WEB_PROXY_IP`, proxies `/api` to the API;
uvicorn takes `X-Forwarded-For` only from that address (`FORWARDED_ALLOW_IPS`). The API, the
RabbitMQ UI and Prometheus listen on `127.0.0.1` only; reach them over SSH.

The containers are hardened the same way in both compose files: images pinned by digest,
`no-new-privileges`, no Linux capabilities except the few the postgres and rabbitmq
entrypoints need, read-only app containers with a tmpfs `/tmp` under an init process, and
each service gets only the secrets it uses. The deployed stack also rotates container logs.

Backups: `deploy/backup.sh`, run nightly by `jobmatcher-backup@<env>.timer`, dumps this
database (and job-ingestor's when `BACKUP_INGESTOR_DIR` names its stack), verifies the dump,
encrypts it with age to a key kept off the host, keeps it 7 days and optionally copies it off
the host for 30. The Windows runner has no such timer; it has the dumps `deploy-local` takes
before each migration. A restore goes into a recreated database in one transaction
(`pg_restore --single-transaction --exit-on-error`) that then replaces the live one; after it,
`deploy/restore-erasures.sql` deletes again the CVs and accounts that were deleted after the
dump, and ends every session (deploy/README.md, Restore).

---

## 13. Milestones

| # | Milestone | Done when |
|---|---|---|
| M1 | Skeleton | compose up, Alembic migration, `/healthz`, CI with lint + tests |
| M2 | Ingestion | Greenhouse + Lever adapters, worker with dedupe, retries, DLQ; jobs visible in DB |
| M3 | Search | embeddings, hybrid search, `/jobs/search` with filters; retrieval eval numbers in README |
| M4 | Agent | tools + loop + `/chat` SSE; CV upload and `compare_with_cv` |
| M5 | Polish | Ashby + Workday adapters, outbox relay, minimal web UI, architecture diagram in README |
| M6 | Deployment | Compose stack deployed by CI/CD (a Terraform deployment to GCP was planned and is not built) |

---

## 14. Decisions and trade-offs

| Decision | Alternatives considered | Why |
|---|---|---|
| Postgres + pgvector | Qdrant, Weaviate | One database for relational filters, full-text and vectors; filtering + fusion in one query; fewer moving parts. |
| RabbitMQ between the services, HTTP into this one | Celery, plain asyncio tasks, a queue consumer in this service | Explicit queues, DLQ and retry topology; matches production experience. job-ingestor owns all of it: it declares the queues, binds `job.discovered` and `source.crawled` on the `jobs` exchange, and its repeater consumes them and posts to `/ingest/*` at a pace a local LLM can take. This service consumes nothing. Only `outbox-relay` talks to the broker: it declares the durable `jobs` topic exchange and publishes through `aio-pika` with publisher confirms (`messaging.py`, `outbox/relay.py`). |
| LangGraph for the agent | Hand-written loop, Pydantic AI, OpenAI Agents SDK, Claude Agent SDK / tool runner, LlamaIndex | Owner's decision: the control flow becomes an explicit graph that can take a checkpointer, human-in-the-loop interrupts and more nodes without a rewrite. Only the orchestration moved: no LangChain chat models, so Message Batches, cache breakpoints, effort and the ledger write on every call stay in `llm.py`, and the scripted fake model still drives the tests. |
| OpenTelemetry spans in the wrapper and agent | OpenInference instrumentors, Langfuse or LangSmith SDKs, logs only | The two places that see every call (`llm.py`, `agent/graph.py`) emit the spans, so the raw-`httpx` OpenAI-compatible client is covered too, which SDK instrumentors would miss. Plain OTLP keeps the backend swappable; Phoenix is one container, where self-hosted Langfuse needs ClickHouse, Redis and S3. Only `opentelemetry-api` is a core dependency. |
| Local multilingual embeddings | Hosted embedding API | Free, offline, good Czech support; swappable behind an interface. |
| LLM structured extraction at ingest | Regex/heuristics | Years required, remote policy and seniority are written in free text in dozens of styles; extraction once at ingest makes filtering cheap at query time. |
| Outbox for events | Publish directly after commit | No lost or phantom events if the process dies between commit and publish: the relay marks rows published only after the broker confirmed them, so delivery is at least once and consumers deduplicate on `event_id`. No queue is bound to `job.created`, `job.updated` or `job.closed` yet and publishing is not `mandatory`, so the broker drops them until a consumer binds one. |
| Docker Compose on one host, deployed by GitHub Actions | Terraform on GCP (planned at first, never built); PaaS hosts such as Fly, Railway or Render with a hosted broker | The same image and nearly the same compose file run locally and deployed. The three services (job-ingestor, this one, job-matcher-web) share one broker and one Docker network on the host, and low traffic fits one machine. The cost is no failover: a host outage stops everything, and nightly encrypted dumps are the recovery path. |
