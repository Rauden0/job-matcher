"""dedup key folds accents of title and location too; a name without Latin letters keys in full

Revision ID: 0020
Revises: 0019
Create Date: 2026-11-30
"""

from alembic import op

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None

OLD_COMPANY_KEY = "regexp_replace(lower(public.immutable_unaccent(company)), '[^a-z0-9]', '', 'g')"
COMPANY_KEY = f"coalesce(nullif({OLD_COMPANY_KEY}, ''), lower(public.immutable_unaccent(company)))"
DEDUP_KEY = (
    f"left({COMPANY_KEY}, 6) || '|' || lower(public.immutable_unaccent(title))"
    " || '|' || left(lower(public.immutable_unaccent(coalesce(location_raw, ''))), 4)"
)
OLD_DEDUP_KEY = (
    f"left({OLD_COMPANY_KEY}, 6) || '|' || lower(title)"
    " || '|' || left(lower(coalesce(location_raw, '')), 4)"
)
URL_HOST = (
    r"regexp_replace(lower(substring(j.url from"
    r" '^[a-zA-Z][a-zA-Z0-9+.-]*://(?:[^/?#@]*@)?([^/?#:]+)')), '^www\.', '')"
)
EMPLOYER_KINDS = (
    "ARRAY['ashby', 'bamboohr', 'breezy', 'greenhouse', 'lever', 'personio', 'pinpoint',"
    " 'recruitee', 'smartrecruiters', 'teamtailor', 'workable', 'workday']"
)


def _backfill(company_key: str) -> str:
    """Same rule as repository.assign_canonical, over every open group."""
    return f"""
    WITH member AS (
        SELECT j.id, j.source_id, j.dedup_key, j.first_seen_at,
               length(j.description) AS len,
               {company_key} AS company_key,
               {URL_HOST} AS url_host,
               EXISTS (
                   SELECT 1 FROM source s
                   WHERE s.id = j.source_id AND s.kind = ANY({EMPLOYER_KINDS})
               ) AS employer
        FROM job j
        WHERE j.status = 'open'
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
                    WHEN g.len < 300 AND c.len >= 300 THEN g.canon
                    WHEN g.len >= 300 AND g.source_id <> c.source_id AND (
                        SELECT 1 - (a.embedding <=> b.embedding)
                        FROM job_chunk a, job_chunk b
                        WHERE a.job_id = g.id AND a.ord = 0 AND b.job_id = g.canon AND b.ord = 0
                    ) >= 0.9 THEN g.canon
               END AS canonical
        FROM grp g JOIN grp c ON c.id = g.canon
    )
    UPDATE job SET canonical_job_id = d.canonical
    FROM decided d
    WHERE job.id = d.id AND d.canonical IS NOT NULL
"""


BACKFILL_CANONICAL = _backfill(COMPANY_KEY)
# With the old key an empty company key matches as 0016 let it.
OLD_BACKFILL_CANONICAL = _backfill(OLD_COMPANY_KEY).replace(
    "g.company_key <> '' AND c.company_key <> '' AND ", ""
)


def _rekey(expression: str, backfill: str) -> None:
    op.execute(
        "ALTER TABLE job DROP COLUMN dedup_key,"
        f" ADD COLUMN dedup_key text GENERATED ALWAYS AS ({expression}) STORED"
    )
    op.execute("CREATE INDEX job_dedup_key ON job (dedup_key) WHERE status = 'open'")
    op.execute("UPDATE job SET canonical_job_id = NULL WHERE canonical_job_id IS NOT NULL")
    op.execute(backfill)
    # Search and chat answers cached before now may show jobs this hides.
    op.execute("UPDATE index_version SET version = version + 1")


def upgrade() -> None:
    _rekey(DEDUP_KEY, BACKFILL_CANONICAL)


def downgrade() -> None:
    _rekey(OLD_DEDUP_KEY, OLD_BACKFILL_CANONICAL)
