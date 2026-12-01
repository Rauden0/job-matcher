from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import (
    BigInteger,
    Boolean,
    ColumnElement,
    DateTime,
    SmallInteger,
    Text,
    all_,
    any_,
    bindparam,
    delete,
    func,
    literal,
    literal_column,
    or_,
    select,
    text,
    true,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import BindParameter
from sqlalchemy.sql.selectable import Exists

from jobmatcher.db.models import (
    COMPANY_KEY_SQL,
    DEDUP_KEY_SQL,
    Cv,
    IndexVersion,
    Job,
    JobChunk,
    JobListing,
    ListingScope,
    LlmUsage,
    Outbox,
    Source,
)
from jobmatcher.db.session import affected_rows
from jobmatcher.domain import (
    EMPLOYER_SOURCE_KINDS,
    JOB_CLOSED,
    JOB_CREATED,
    JOB_UPDATED,
    THIN_DESCRIPTION_CHARS,
    Chunk,
    ExtractionStatus,
    JobChanged,
    JobClosed,
    JobFacts,
)
from jobmatcher.errors import NotFound


@dataclass(frozen=True)
class PostingRecord:
    kind: str
    company: str
    external_id: str
    url: str
    title: str
    location: str | None
    description: str
    content_hash: bytes
    crawled_at: datetime | None = None
    source: str | None = None


@dataclass(frozen=True)
class Derivation:
    """Which extraction prompt and embedding model produced a job's facts and chunks."""

    extraction_version: int | None
    embedding_model: str | None


async def get_or_create_source(session: AsyncSession, kind: str, company: str) -> int:
    """Reads first: an upsert would lock the row until commit, so a long listing sync of a
    source would block every job.discovered of that source."""
    find = select(Source.id).where(Source.kind == kind, Source.company == company)
    source_id = (await session.execute(find)).scalar_one_or_none()
    if source_id is not None:
        return source_id
    create = (
        insert(Source)
        .values(kind=kind, company=company)
        .on_conflict_do_nothing(index_elements=["kind", "company"])
        .returning(Source.id)
    )
    source_id = (await session.execute(create)).scalar_one_or_none()
    return source_id if source_id is not None else (await session.execute(find)).scalar_one()


async def get_job(session: AsyncSession, job_id: int) -> Job:
    job = await session.get(Job, job_id)
    if job is None:
        raise NotFound("job", job_id)
    return job


async def find_job(session: AsyncSession, source_id: int, external_id: str) -> Job | None:
    stmt = select(Job).where(Job.source_id == source_id, Job.external_id == external_id)
    return (await session.execute(stmt)).scalar_one_or_none()


def _has_chunks() -> Exists:
    """False for a long-closed job whose chunks retention deleted: no search can find it."""
    return select(JobChunk.id).where(JobChunk.job_id == Job.id).exists()


async def has_chunks(session: AsyncSession, job_id: int) -> bool:
    stmt = select(Job.id).where(Job.id == job_id, _has_chunks())
    return (await session.execute(stmt)).first() is not None


def _not_older(incoming: datetime | None) -> ColumnElement[bool]:
    if incoming is None:
        return true()
    return or_(Job.crawled_at.is_(None), Job.crawled_at <= incoming)


def is_stale(job: Job, crawled_at: datetime | None) -> bool:
    """A redelivered event crawled before the stored version must not overwrite it."""
    return crawled_at is not None and job.crawled_at is not None and crawled_at < job.crawled_at


async def touch_job(
    session: AsyncSession,
    job_id: int,
    crawled_at: datetime | None = None,
    *,
    new_url: str | None = None,
) -> bool:
    """Marks a posting with unchanged content as seen, moving it to ``new_url`` when its link
    changed; a new link or a closed job reopening is announced as job.updated."""
    before = await _lock_job_groups(session, Job.id == job_id)
    if before is None:
        return False
    result = await session.execute(
        update(Job)
        .where(Job.id == job_id, _not_older(crawled_at))
        .values(
            last_seen_at=func.now(),
            status="open",
            crawled_at=func.coalesce(crawled_at, Job.crawled_at),
            url=func.coalesce(new_url, Job.url),
        )
        .returning(Job.id)
    )
    if result.scalar_one_or_none() is None:
        return False
    key, status = before
    if status != "open":
        await assign_canonical(session, {key}, [job_id])
    if status != "open" or new_url is not None:
        await add_updated_events(session, [job_id])
        await bump_index_version(session)
    return True


async def _lock_job_groups(
    session: AsyncSession, where: ColumnElement[bool], *, extra: set[str] | None = None
) -> tuple[str, str] | None:
    """Locks the group of the single job ``where`` selects (and ``extra``), then the row; returns
    the row's dedup_key and status as of the lock."""
    unlocked = await session.execute(select(Job.dedup_key).where(where))
    keys = set(unlocked.scalars()) | (extra or set())
    await lock_groups(session, keys)
    row = (
        await session.execute(select(Job.dedup_key, Job.status).where(where).with_for_update())
    ).one_or_none()
    if row is None:
        return None
    # The key moved between the read and the lock (a concurrent upsert of the same job).
    await lock_groups(session, {row.dedup_key} - keys)
    return row.dedup_key, row.status


async def upsert_job(
    session: AsyncSession,
    source_id: int,
    record: PostingRecord,
    facts: JobFacts,
    extraction_status: ExtractionStatus,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    derivation: Derivation = Derivation(None, None),
    *,
    failed_attempt: bool = False,
) -> int | None:
    """Insert or replace a job and its chunks, and enqueue a job.created / job.updated event.

    Returns None, changing nothing, when the stored job was crawled later than ``record``.
    Must run inside the caller's transaction: the outbox row commits atomically with the data.
    """
    values = {
        "source_id": source_id,
        "external_id": record.external_id,
        "url": record.url,
        "title": record.title,
        "company": record.company,
        "location_raw": record.location,
        "description": record.description,
        "content_hash": record.content_hash,
        "seniority": facts.seniority,
        "years_required_min": facts.years_required_min,
        "remote_policy": facts.remote_policy,
        "office_city": facts.office_city,
        "salary_min": facts.salary_min,
        "salary_max": facts.salary_max,
        "currency": facts.currency,
        "contract_type": facts.contract_type,
        "tech_stack": facts.tech_stack,
        "required_skills": facts.required_skills,
        "nice_to_have_skills": facts.nice_to_have_skills,
        "extraction_status": extraction_status,
        "extraction_version": derivation.extraction_version,
        # New content starts a new count; a synchronous extraction that failed is its first
        # attempt, retried by the next reextract round.
        "extraction_attempts": 1 if failed_attempt else 0,
        "extraction_retry_at": None,
        "status": "open",
        "last_seen_at": func.now(),
        "crawled_at": record.crawled_at,
    }
    new_key = (await session.execute(_DEDUP_KEY_OF, _dedup_inputs(record))).scalar_one()
    existing = (Job.source_id == source_id) & (Job.external_id == record.external_id)
    before = await _lock_job_groups(session, existing, extra={new_key})
    update_values = {k: v for k, v in values.items() if k not in {"source_id", "external_id"}}
    update_values["crawled_at"] = func.coalesce(record.crawled_at, Job.crawled_at)
    stmt = (
        insert(Job)
        .values(**values)
        .on_conflict_do_update(
            index_elements=["source_id", "external_id"],
            set_=update_values,
            where=_not_older(record.crawled_at),
        )
        .returning(Job.id, literal_column("xmax = 0", Boolean).label("inserted"))
    )
    row = (await session.execute(stmt)).one_or_none()
    if row is None:
        return None
    job_id, inserted = row

    await session.execute(delete(JobChunk).where(JobChunk.job_id == job_id))
    session.add_all(
        JobChunk(
            job_id=job_id,
            ord=c.ord,
            section=c.section,
            content=c.content,
            embedding=e,
            embedding_model=derivation.embedding_model,
        )
        for c, e in zip(chunks, embeddings, strict=True)
    )
    changed = JobChanged(
        job_id=job_id,
        kind=record.kind,
        source=record.source or record.company,
        external_id=record.external_id,
        url=record.url,
    )
    session.add(
        Outbox(topic=JOB_CREATED if inserted else JOB_UPDATED, payload=changed.model_dump())
    )
    await session.flush()
    await assign_canonical(session, {new_key} | ({before[0]} if before else set()), [job_id])
    await bump_index_version(session)
    return job_id


async def bump_index_version(session: AsyncSession) -> None:
    """Call last in a transaction that changes the job index: the row lock it takes orders
    those transactions by commit, and is held only until that commit. Creates the row when a
    database was set up without migration 0010, so invalidation never silently stops."""
    stmt = insert(IndexVersion).values(id=True, version=1)
    stmt = stmt.on_conflict_do_update(
        index_elements=[IndexVersion.id], set_={"version": IndexVersion.version + 1}
    )
    await session.execute(stmt)


_DEDUP_KEY_OF = text(
    f"SELECT {DEDUP_KEY_SQL} FROM (SELECT CAST(:company AS text) AS company,"
    " CAST(:title AS text) AS title, CAST(:location_raw AS text) AS location_raw) AS job"
)


def _dedup_inputs(record: PostingRecord) -> dict[str, str | None]:
    return {"company": record.company, "title": record.title, "location_raw": record.location}


# Two full postings with the same blocking key from different sources are the same job only
# when their first chunks also agree. A thin board stub needs no text match.
FULL_DUPLICATE_MIN_SIMILARITY = 0.9

# The site a posting links to, without "www.". Not the registrable domain, which would join
# every tenant of a hosted ATS (acme.teamtailor.com and beta.teamtailor.com).
URL_HOST_SQL = (
    r"regexp_replace(lower(substring(j.url from"
    r" '^[a-zA-Z][a-zA-Z0-9+.-]*://(?:[^/?#@]*@)?([^/?#:]+)')), '^www\.', '')"
)

# The canonical copy is the employer's own, else the first seen, else the fullest: a padded
# copy that appears later on a board must not hide the original. A copy is hidden behind it
# only when both name the same company in full or link to the same site ("Skoda Auto
# Recruiting" and "Škoda Auto a.s." share the key prefix). The employer's own posting carries
# the ingestor's slug ("acme") where boards write "Acme s.r.o.", so behind it a prefix of the
# name is enough.
_ASSIGN_CANONICAL = text(
    f"""
    WITH member AS (
        SELECT j.id, j.source_id, j.dedup_key, j.first_seen_at,
               length(j.description) AS len,
               {COMPANY_KEY_SQL} AS company_key,
               {URL_HOST_SQL} AS url_host,
               EXISTS (
                   SELECT 1 FROM source s
                   WHERE s.id = j.source_id AND s.kind = ANY(:employer_kinds)
               ) AS employer
        FROM job j
        WHERE j.status = 'open' AND j.dedup_key = ANY(:keys)
    ),
    grp AS (
        SELECT m.*,
               first_value(m.id) OVER (
                   PARTITION BY m.dedup_key
                   ORDER BY m.employer DESC, m.first_seen_at, m.len DESC, m.id
               ) AS canon
        FROM member m
    ),
    decided AS (
        SELECT g.id,
               CASE WHEN g.id = g.canon THEN NULL
                    WHEN NOT (
                        (g.company_key <> '' AND c.company_key <> '' AND (
                            g.company_key = c.company_key
                            OR (c.employer AND (
                                starts_with(g.company_key, c.company_key)
                                OR starts_with(c.company_key, g.company_key)
                            ))
                        ))
                        OR coalesce(g.url_host = c.url_host, false)
                    ) THEN NULL
                    WHEN g.len < :thin AND c.len >= :thin THEN g.canon
                    WHEN g.len >= :thin AND g.source_id <> c.source_id AND (
                        SELECT 1 - (a.embedding <=> b.embedding)
                        FROM job_chunk a, job_chunk b
                        WHERE a.job_id = g.id AND a.ord = 0 AND b.job_id = g.canon AND b.ord = 0
                          AND a.embedding_model IS NOT DISTINCT FROM b.embedding_model
                    ) >= :min_similarity THEN g.canon
               END AS canonical
        FROM grp g JOIN grp c ON c.id = g.canon
    )
    UPDATE job SET canonical_job_id = d.canonical
    FROM decided d
    WHERE job.id = d.id AND job.canonical_job_id IS DISTINCT FROM d.canonical
    """
)


# Advisory locks live in the shared lock table (max_locks_per_transaction * max_connections
# entries), so groups hash into a bounded number of buckets instead of one lock per group.
GROUP_LOCK_SPACE = 70_007
GROUP_LOCK_BUCKETS = 1024

_LOCK_BUCKETS = text(
    """
    SELECT pg_advisory_xact_lock(:space, b)
    FROM (SELECT DISTINCT hashtext(k) & :mask AS b FROM unnest(CAST(:keys AS text[])) k) s
    ORDER BY b
    """
)


async def lock_groups(session: AsyncSession, keys: set[str]) -> None:
    """Serialises writers of the ``keys`` dedup groups until commit. Every writer takes these
    before writing any job row, in bucket order, so writers cannot deadlock each other."""
    if keys:
        await session.execute(
            _LOCK_BUCKETS,
            {"space": GROUP_LOCK_SPACE, "mask": GROUP_LOCK_BUCKETS - 1, "keys": sorted(keys)},
        )


# A job pointing at a canonical that closed or left its group (a stale assignment) is shown
# again; its own group's next recompute decides it anew.
_RELEASE_FOREIGN = text(
    """
    UPDATE job j SET canonical_job_id = NULL
    FROM job c
    WHERE j.canonical_job_id = c.id AND c.id = ANY(CAST(:ids AS bigint[]))
      AND (c.status <> 'open' OR c.dedup_key <> j.dedup_key OR j.status <> 'open')
    """
)


async def assign_canonical(
    session: AsyncSession, keys: set[str], moved: Sequence[int] = ()
) -> None:
    """Point every duplicate in the ``keys`` groups at the group's canonical open posting
    (``canonical_job_id``); the canonical posting and distinct jobs get NULL. ``moved`` are
    jobs that changed group or status, whose stale duplicates elsewhere are released."""
    if not keys:
        return
    ordered = sorted(keys)
    await lock_groups(session, keys)
    await session.execute(
        _ASSIGN_CANONICAL,
        {
            "keys": ordered,
            "employer_kinds": sorted(EMPLOYER_SOURCE_KINDS),
            "thin": THIN_DESCRIPTION_CHARS,
            "min_similarity": FULL_DUPLICATE_MIN_SIMILARITY,
        },
    )
    if moved:
        await session.execute(_RELEASE_FOREIGN, {"ids": list(moved)})


async def close_unlisted_jobs(
    session: AsyncSession, source_id: int, listed_at: datetime | None = None
) -> int:
    """Closes the source's open jobs that no scope lists (no `job_listing` row).

    ``listed_at`` (the closing listing's crawl time) spares jobs seen after it: their
    job.discovered was crawled later than the listing that omits them. A closed job keeps
    ``listed_at`` as its crawl time, so an older event cannot reopen it."""
    crawled_at = None if listed_at is None else func.greatest(Job.crawled_at, listed_at)
    return await _close_jobs(session, _unlisted(source_id, listed_at), crawled_at)


def _unlisted(source_id: int, listed_at: datetime | None) -> ColumnElement[bool]:
    listing = select(JobListing.external_id).where(
        JobListing.source_id == Job.source_id, JobListing.external_id == Job.external_id
    )
    unlisted = (Job.source_id == source_id) & (Job.status == "open") & ~listing.exists()
    if listed_at is None:
        return unlisted
    return unlisted & (func.coalesce(Job.crawled_at, Job.last_seen_at) < listed_at)


async def close_stale_jobs(session: AsyncSession, max_unseen: timedelta) -> int:
    """Close open jobs that no crawl has listed for longer than `max_unseen`."""
    stale = (Job.status == "open") & (Job.last_seen_at < func.now() - max_unseen)
    return await _close_jobs(session, stale)


async def _close_jobs(
    session: AsyncSession,
    where: ColumnElement[bool],
    crawled_at: ColumnElement[datetime | None] | None = None,
) -> int:
    keys = await _lock_keys_of(session, where)
    closed = (
        await session.execute(
            update(Job)
            .where(where)
            .values(
                status="closed",
                canonical_job_id=None,
                crawled_at=Job.crawled_at if crawled_at is None else crawled_at,
            )
            .returning(Job.id, Job.external_id, Job.dedup_key)
        )
    ).all()
    await assign_canonical(session, keys | {key for _, _, key in closed}, [i for i, _, _ in closed])
    session.add_all(
        Outbox(
            topic=JOB_CLOSED,
            payload=JobClosed(job_id=job_id, external_id=external_id).model_dump(),
        )
        for job_id, external_id, _ in closed
    )
    if closed:
        await bump_index_version(session)
    return len(closed)


async def _lock_keys_of(session: AsyncSession, where: ColumnElement[bool]) -> set[str]:
    keys = set((await session.execute(select(Job.dedup_key).distinct().where(where))).scalars())
    await lock_groups(session, keys)
    return keys


def _ids_param(ids: set[str]) -> BindParameter[Sequence[str]]:
    values: Sequence[str] = sorted(ids)
    return bindparam("external_ids", values, type_=ARRAY(Text))


@dataclass(frozen=True)
class ListingSync:
    reopened: int
    closed: int
    stale: bool = False


# One listing sync per source at a time: what a complete listing closes depends on the
# job_listing rows of every scope of the source.
LISTING_LOCK_SPACE = 70_011
_LOCK_SOURCE_LISTINGS = text("SELECT pg_advisory_xact_lock(:space, :source)")


async def sync_listing(
    session: AsyncSession,
    source_id: int,
    listed_ids: set[str],
    complete: bool,
    listed_at: datetime | None = None,
    *,
    scope: str,
    forget_after: timedelta | None = None,
) -> ListingSync:
    """Applies one ``scope``'s listing of a source: reopens and marks seen the listed jobs and
    records that the scope lists them. A complete listing first drops the scope's other ids
    and the ids no scope has listed for ``forget_after`` (a removed search, or a sender that
    now sends a narrower scope), then closes the jobs no scope lists. A listing crawled before
    the scope's last applied one changes nothing, and neither does an empty one."""
    if not listed_ids:
        return ListingSync(0, 0)
    await session.execute(_LOCK_SOURCE_LISTINGS, {"space": LISTING_LOCK_SPACE, "source": source_id})
    if not await _claim_scope(session, source_id, scope, listed_at):
        return ListingSync(0, 0, stale=True)
    if complete:
        await _forget_unlisted(session, source_id, scope, listed_ids, forget_after)
    await _record_listed(session, source_id, scope, listed_ids, listed_at)
    reopenable = _reopenable(source_id, listed_ids, listed_at)
    # Every group lock this sync needs, in one call and so in bucket order, before it writes
    # its first job row: reopening first and locking the closing groups afterwards could
    # deadlock with another writer. The listed jobs' groups are included for the heartbeat,
    # which takes row locks last and must not wait for a group lock after them.
    listed = _listed(source_id, listed_ids)
    changing = listed | _unlisted(source_id, listed_at) if complete else listed
    await _lock_keys_of(session, changing)
    reopened = await _reopen(session, reopenable, listed_at)
    closed = await close_unlisted_jobs(session, source_id, listed_at) if complete else 0
    await _mark_seen(session, source_id, listed_ids, listed_at)
    if reopened and not closed:
        await bump_index_version(session)
    return ListingSync(reopened, closed)


async def _claim_scope(
    session: AsyncSession, source_id: int, scope: str, listed_at: datetime | None
) -> bool:
    """Records ``listed_at`` as the scope's last applied crawl; False when it is older."""
    stored = ListingScope.crawled_at
    claim = (
        insert(ListingScope)
        .values(source_id=source_id, scope=scope, crawled_at=listed_at)
        .on_conflict_do_update(
            index_elements=[ListingScope.source_id, ListingScope.scope],
            set_={
                "crawled_at": stored if listed_at is None else listed_at,
                "applied_at": func.now(),
            },
            where=None if listed_at is None else or_(stored.is_(None), stored <= listed_at),
        )
        .returning(ListingScope.scope)
    )
    return (await session.execute(claim)).first() is not None


async def _forget_unlisted(
    session: AsyncSession,
    source_id: int,
    scope: str,
    listed_ids: set[str],
    forget_after: timedelta | None,
) -> None:
    unlisted = (JobListing.scope == scope) & (
        JobListing.external_id != all_(_ids_param(listed_ids))
    )
    if forget_after is not None:
        unlisted = unlisted | (JobListing.last_listed_at < func.now() - forget_after)
    await session.execute(delete(JobListing).where(JobListing.source_id == source_id, unlisted))


async def _record_listed(
    session: AsyncSession,
    source_id: int,
    scope: str,
    listed_ids: set[str],
    listed_at: datetime | None,
) -> None:
    rows = select(
        literal(source_id, SmallInteger),
        literal(scope, Text),
        func.unnest(_ids_param(listed_ids)),
        func.now() if listed_at is None else literal(listed_at, DateTime(timezone=True)),
    )
    stmt = insert(JobListing).from_select(
        ["source_id", "scope", "external_id", "last_listed_at"], rows
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=[JobListing.source_id, JobListing.scope, JobListing.external_id],
        set_={
            "last_listed_at": func.greatest(JobListing.last_listed_at, stmt.excluded.last_listed_at)
        },
    )
    await session.execute(stmt)


def _listed(source_id: int, listed_ids: set[str]) -> ColumnElement[bool]:
    return (Job.source_id == source_id) & (Job.external_id == any_(_ids_param(listed_ids)))


def _reopenable(
    source_id: int, listed_ids: set[str], listed_at: datetime | None
) -> ColumnElement[bool]:
    """Listed closed jobs, unless a later listing closed them or their chunks are gone (a
    job.discovered then indexes them again)."""
    closed = _listed(source_id, listed_ids) & (Job.status == "closed") & _has_chunks()
    if listed_at is None:
        return closed
    return closed & (func.coalesce(Job.crawled_at, Job.last_seen_at) <= listed_at)


def _crawled_at(listed_at: datetime | None) -> ColumnElement[datetime | None]:
    """A job a listing saw keeps that listing's crawl time, so an older event cannot revert
    what the listing established."""
    if listed_at is None:
        return Job.crawled_at.expression
    return func.greatest(Job.crawled_at, listed_at)


async def _reopen(
    session: AsyncSession, closed: ColumnElement[bool], listed_at: datetime | None
) -> int:
    seen_at = func.now() if listed_at is None else listed_at
    keys = await _lock_keys_of(session, closed)
    reopened = (
        await session.execute(
            update(Job)
            .where(closed)
            .values(status="open", last_seen_at=seen_at, crawled_at=_crawled_at(listed_at))
            .returning(Job.id, Job.dedup_key)
        )
    ).all()
    ids = [job_id for job_id, _ in reopened]
    await assign_canonical(session, keys | {key for _, key in reopened}, ids)
    await add_updated_events(session, ids)
    return len(ids)


async def _mark_seen(
    session: AsyncSession, source_id: int, listed_ids: set[str], listed_at: datetime | None
) -> None:
    """The heartbeat of the listed open jobs, last because it locks rows: rows another writer
    holds are skipped rather than waited for, and the group locks were taken before it
    (`sync_listing`), so nothing another writer holds is waited for after these."""
    seen_at = func.now() if listed_at is None else listed_at
    listed = _listed(source_id, listed_ids)
    free = select(Job.id).where(listed, Job.status == "open").with_for_update(skip_locked=True)
    await session.execute(
        update(Job)
        .where(Job.id.in_(free.scalar_subquery()))
        .values(
            last_seen_at=func.greatest(Job.last_seen_at, seen_at),
            crawled_at=_crawled_at(listed_at),
        )
    )


async def add_updated_events(session: AsyncSession, job_ids: list[int]) -> None:
    """job.updated for jobs whose searchable version changed without a re-index (reopened,
    moved to a new link, facts extracted again), with the stored url."""
    if not job_ids:
        return
    changed = select(
        literal(JOB_UPDATED),
        func.jsonb_build_object(
            "job_id",
            Job.id,
            "kind",
            Source.kind,
            "source",
            Source.company,
            "external_id",
            Job.external_id,
            "url",
            Job.url,
        ),
    ).join(Source, Source.id == Job.source_id)
    changed = changed.where(Job.id == any_(bindparam("ids", job_ids, type_=ARRAY(BigInteger))))
    await session.execute(
        insert(Outbox).from_select(["topic", "payload"], changed.order_by(Job.id))
    )


def cv_expires_at(lifetime: timedelta) -> ColumnElement[datetime]:
    """When retention deletes a CV: `lifetime` after the upload, however often the CV is used.
    The API reports this and `delete_expired_cvs` deletes by it, both in SQL, so the date a
    user is shown and the deletion cannot disagree."""
    return Cv.created_at + lifetime


async def delete_expired_cvs(session: AsyncSession, now: datetime, lifetime: timedelta) -> int:
    return await affected_rows(session, delete(Cv).where(cv_expires_at(lifetime) < now))


async def delete_outbox_published_before(session: AsyncSession, cutoff: datetime) -> int:
    return await affected_rows(session, delete(Outbox).where(Outbox.published_at < cutoff))


async def delete_closed_chunks_before(session: AsyncSession, cutoff: datetime) -> int:
    """Chunks of closed jobs last listed before `cutoff`: they fill the vector index, whose
    filtered scan then finds fewer open jobs."""
    closed = select(Job.id).where(Job.status == "closed", Job.last_seen_at < cutoff)
    return await affected_rows(session, delete(JobChunk).where(JobChunk.job_id.in_(closed)))


async def forget_usage_clients_before(session: AsyncSession, cutoff: datetime) -> int:
    return await affected_rows(
        session,
        update(LlmUsage)
        .where(LlmUsage.created_at < cutoff, LlmUsage.client_id.is_not(None))
        .values(client_id=None),
    )
