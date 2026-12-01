"""dedup canonical is the employer's own copy, else the first seen; matches need the full name

Revision ID: 0016
Revises: 0015
Create Date: 2026-11-30
"""

from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None

COMPANY_KEY = "regexp_replace(lower(public.immutable_unaccent(company)), '[^a-z0-9]', '', 'g')"
URL_HOST = (
    r"regexp_replace(lower(substring(j.url from"
    r" '^[a-zA-Z][a-zA-Z0-9+.-]*://(?:[^/?#@]*@)?([^/?#:]+)')), '^www\.', '')"
)
EMPLOYER_KINDS = (
    "ARRAY['ashby', 'bamboohr', 'breezy', 'greenhouse', 'lever', 'personio', 'pinpoint',"
    " 'recruitee', 'smartrecruiters', 'teamtailor', 'workable', 'workday']"
)

# Same rule as repository.assign_canonical, over every open group.
BACKFILL_CANONICAL = f"""
    WITH member AS (
        SELECT j.id, j.source_id, j.dedup_key, j.first_seen_at,
               length(j.description) AS len,
               {COMPANY_KEY} AS company_key,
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
                        g.company_key = c.company_key
                        OR coalesce(g.url_host = c.url_host, false)
                        OR (c.employer AND (
                            starts_with(g.company_key, c.company_key)
                            OR starts_with(c.company_key, g.company_key)
                        ))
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

# 0009's rule: the longest description is canonical.
OLD_BACKFILL_CANONICAL = f"""
    WITH grp AS (
        SELECT j.id, j.source_id, length(j.description) AS len,
               {COMPANY_KEY} AS company_key,
               first_value(j.id) OVER (
                   PARTITION BY j.dedup_key ORDER BY length(j.description) DESC, j.id
               ) AS canon
        FROM job j
        WHERE j.status = 'open'
    ),
    decided AS (
        SELECT g.id,
               CASE WHEN g.id = g.canon THEN NULL
                    WHEN g.len < 300 AND c.len >= 300 AND (
                        starts_with(g.company_key, c.company_key)
                        OR starts_with(c.company_key, g.company_key)
                    ) THEN g.canon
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


def _reassign(backfill: str) -> None:
    op.execute("UPDATE job SET canonical_job_id = NULL WHERE canonical_job_id IS NOT NULL")
    op.execute(backfill)


def upgrade() -> None:
    _reassign(BACKFILL_CANONICAL)


def downgrade() -> None:
    _reassign(OLD_BACKFILL_CANONICAL)
