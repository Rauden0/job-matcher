import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CHAR,
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    LargeBinary,
    Numeric,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

EMBEDDING_DIM = 384
# Blocking key of cross-source duplicates: company names agreeing on their first letters
# ("Thermo Fisher Scientific" vs. "thermofisher"), the same title, the same location prefix
# ("Brno – Černovice" vs. "Brno, Czechia"; generic titles repeat across a company's offices).
# Accents are folded, not dropped, so "Škoda" and "Skoda" agree. A name with no Latin letter
# or digit (Cyrillic, say) keeps its whole folded form, so that such names do not all agree.
COMPANY_KEY_SQL = (
    "coalesce(nullif(regexp_replace(lower(public.immutable_unaccent(company)),"
    " '[^a-z0-9]', '', 'g'), ''), lower(public.immutable_unaccent(company)))"
)
DEDUP_KEY_SQL = (
    f"left({COMPANY_KEY_SQL}, 6) || '|' || lower(public.immutable_unaccent(title))"
    " || '|' || left(lower(public.immutable_unaccent(coalesce(location_raw, ''))), 4)"
)
# What the city filter searches: office city and raw location without case or accents, so that
# "Plzen" finds "Plzeň"; search/hybrid.py folds the city's names with the same functions.
LOCATION_KEY_SQL = (
    "lower(public.immutable_unaccent("
    "coalesce(office_city, '') || ' | ' || coalesce(location_raw, '')))"
)


class Base(DeclarativeBase):
    pass


class Source(Base):
    __tablename__ = "source"
    __table_args__ = (UniqueConstraint("kind", "company"),)

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    kind: Mapped[str] = mapped_column(Text)
    company: Mapped[str] = mapped_column(Text)
    config: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default=text("'{}'"))


class Job(Base):
    __tablename__ = "job"
    __table_args__ = (
        UniqueConstraint("source_id", "external_id"),
        Index(
            "job_open_filters",
            "remote_policy",
            "seniority",
            "years_required_min",
            postgresql_where=text("status = 'open'"),
        ),
        Index("job_tech_stack", "tech_stack", postgresql_using="gin"),
        Index("job_dedup_key", "dedup_key", postgresql_where=text("status = 'open'")),
        Index("job_canonical", "canonical_job_id"),
        Index("job_title_tsv", "title_tsv", postgresql_using="gin"),
        # Cited links are checked against these (cache_store.cited_jobs). Hash: a URL of
        # non-ASCII characters can outgrow what a btree row holds.
        Index(
            "job_open_url",
            "url",
            postgresql_using="hash",
            postgresql_where=text("status = 'open' AND canonical_job_id IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"))
    external_id: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    company: Mapped[str] = mapped_column(Text)
    location_raw: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[bytes] = mapped_column(LargeBinary)

    seniority: Mapped[str | None] = mapped_column(Text)
    years_required_min: Mapped[int | None] = mapped_column(SmallInteger)
    remote_policy: Mapped[str | None] = mapped_column(Text)
    office_city: Mapped[str | None] = mapped_column(Text)
    salary_min: Mapped[int | None]
    salary_max: Mapped[int | None]
    currency: Mapped[str | None] = mapped_column(CHAR(3))
    contract_type: Mapped[str | None] = mapped_column(Text)
    tech_stack: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    required_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    nice_to_have_skills: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    extraction_status: Mapped[str] = mapped_column(Text, server_default="pending")
    extraction_version: Mapped[int | None] = mapped_column(SmallInteger)
    # Failed LLM extractions of the current content; reset when the content changes.
    extraction_attempts: Mapped[int] = mapped_column(SmallInteger, server_default=text("0"))
    extraction_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    status: Mapped[str] = mapped_column(Text, server_default="open")
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    crawled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    dedup_key: Mapped[str] = mapped_column(Text, Computed(DEDUP_KEY_SQL, persisted=True))
    canonical_job_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("job.id", ondelete="SET NULL")
    )
    title_tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('simple'::regconfig, public.immutable_unaccent(title))", persisted=True
        ),
    )
    location_key: Mapped[str] = mapped_column(Text, Computed(LOCATION_KEY_SQL, persisted=True))

    chunks: Mapped[list["JobChunk"]] = relationship(
        back_populates="job", cascade="all, delete-orphan", order_by="JobChunk.ord"
    )


class ListingScope(Base):
    """The last applied `source.crawled` of one ingestor search (scope) of a source; a listing
    crawled before it is stale."""

    __tablename__ = "listing_scope"

    source_id: Mapped[int] = mapped_column(
        ForeignKey("source.id", ondelete="CASCADE"), primary_key=True
    )
    scope: Mapped[str] = mapped_column(Text, primary_key=True)
    crawled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class JobListing(Base):
    """Which scopes of a source list an external id. Keyed by external id, not job id, because
    a listing can arrive before the posting it lists."""

    __tablename__ = "job_listing"
    __table_args__ = (Index("job_listing_job", "source_id", "external_id"),)

    source_id: Mapped[int] = mapped_column(
        ForeignKey("source.id", ondelete="CASCADE"), primary_key=True
    )
    scope: Mapped[str] = mapped_column(Text, primary_key=True)
    external_id: Mapped[str] = mapped_column(Text, primary_key=True)
    last_listed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class JobChunk(Base):
    __tablename__ = "job_chunk"
    __table_args__ = (
        Index("job_chunk_job", "job_id"),
        Index(
            "job_chunk_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("job_chunk_tsv", "tsv", postgresql_using="gin"),
        # Deal-breakers (search/hybrid.py, `exclude`) are looked up in the folded text. Written
        # as Postgres prints it back, so that the model compares equal to the migrated schema.
        Index(
            "job_chunk_folded_tsv",
            text("to_tsvector('simple'::regconfig, immutable_unaccent(content))"),
            postgresql_using="gin",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("job.id", ondelete="CASCADE"))
    ord: Mapped[int] = mapped_column(SmallInteger)
    section: Mapped[str | None] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    embedding_model: Mapped[str | None] = mapped_column(Text)
    tsv: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('simple', content)", persisted=True)
    )

    job: Mapped[Job] = relationship(back_populates="chunks")


class ExtractionBatchJob(Base):
    """A job of a submitted Message Batch whose result is not applied yet. A restarted
    `batch_extract` resumes the batches listed here instead of paying for their jobs again."""

    __tablename__ = "extraction_batch_job"
    __table_args__ = (Index("extraction_batch_job_job", "job_id"),)

    batch_id: Mapped[str] = mapped_column(Text, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("job.id", ondelete="CASCADE"), primary_key=True)
    content_hash: Mapped[bytes] = mapped_column(LargeBinary)
    model: Mapped[str] = mapped_column(Text)
    submitted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Cv(Base):
    __tablename__ = "cv"
    __table_args__ = (Index("cv_owner", "owner_id"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=func.gen_random_uuid()
    )
    owner_id: Mapped[str | None] = mapped_column(Text)
    raw_text: Mapped[str] = mapped_column(Text)
    profile: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Base):
    """An account signed in through Google or GitHub. `session_version` is part of every
    session cookie of the user; raising it (logout) ends all of them. It starts at a random
    value, because a restore or a rollback issues an `id` again."""

    __tablename__ = "users"
    __table_args__ = (UniqueConstraint("provider", "subject", name="users_provider_subject"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    provider: Mapped[str] = mapped_column(Text)
    subject: Mapped[str] = mapped_column(Text)
    email: Mapped[str | None] = mapped_column(Text)
    name: Mapped[str | None] = mapped_column(Text)
    avatar_url: Mapped[str | None] = mapped_column(Text)
    session_version: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_login_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class UsedLoginState(Base):
    """A pending login already finished (or tried), kept until it would have expired anyway."""

    __tablename__ = "used_login_state"
    __table_args__ = (Index("used_login_state_expires", "expires_at"),)

    state_hash: Mapped[bytes] = mapped_column(LargeBinary, primary_key=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Outbox(Base):
    __tablename__ = "outbox"
    __table_args__ = (
        Index("outbox_unpublished", "id", postgresql_where=text("published_at IS NULL")),
        Index(
            "outbox_published",
            "published_at",
            postgresql_where=text("published_at IS NOT NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    topic: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IndexVersion(Base):
    """Single row whose `version` every transaction changing the job index increments."""

    __tablename__ = "index_version"
    __table_args__ = (CheckConstraint("id"),)

    id: Mapped[bool] = mapped_column(primary_key=True, server_default=text("true"))
    version: Mapped[int] = mapped_column(BigInteger)


class LlmUsage(Base):
    __tablename__ = "llm_usage"
    __table_args__ = (
        Index("llm_usage_created", "created_at"),
        Index("llm_usage_client_created", "client_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    purpose: Mapped[str] = mapped_column(Text)
    client_id: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    batch: Mapped[bool] = mapped_column(server_default=text("false"))
    input_tokens: Mapped[int]
    output_tokens: Mapped[int]
    cache_read_tokens: Mapped[int] = mapped_column(server_default=text("0"))
    cache_write_tokens: Mapped[int] = mapped_column(server_default=text("0"))
    cost_usd: Mapped[float] = mapped_column(Numeric(12, 6))
    estimated: Mapped[bool] = mapped_column(server_default=text("false"))


class ChatAnswerCache(Base):
    """A first chat turn: `events` holds `{"events": [...], "jobs": [[url, id, hash], ...]}`,
    the replayable events and the cited jobs a hit is checked against; `key` hashes the rest
    the answer depends on."""

    __tablename__ = "chat_answer_cache"
    __table_args__ = (
        Index("chat_answer_cache_expires", "expires_at"),
        Index("chat_answer_cache_cv", "cv_id"),
    )

    key: Mapped[bytes] = mapped_column(LargeBinary, primary_key=True)
    cv_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("cv.id", ondelete="CASCADE")
    )
    events: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class RateLimit(Base):
    """Fixed-window request counters shared by API replicas; `key` hashes bucket and client."""

    __tablename__ = "rate_limit"
    __table_args__ = (Index("rate_limit_expires", "expires_at"),)

    key: Mapped[bytes] = mapped_column(LargeBinary, primary_key=True)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    hits: Mapped[int]
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
