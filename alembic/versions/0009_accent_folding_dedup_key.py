"""dedup key folds accents instead of dropping accented letters; stubs need the same company

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-28
"""

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

COMPANY_KEY = "regexp_replace(lower(public.immutable_unaccent(company)), '[^a-z0-9]', '', 'g')"
DEDUP_KEY = (
    f"left({COMPANY_KEY}, 6) || '|' || lower(title)"
    " || '|' || left(lower(coalesce(location_raw, '')), 4)"
)
OLD_DEDUP_KEY = (
    "left(regexp_replace(lower(company), '[^a-z0-9]', '', 'g'), 6) || '|' || lower(title)"
    " || '|' || left(lower(coalesce(location_raw, '')), 4)"
)

# Same rule as repository.assign_canonical, over every open group.
BACKFILL_CANONICAL = f"""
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

OLD_BACKFILL_CANONICAL = """
    WITH grp AS (
        SELECT j.id, j.source_id, length(j.description) AS len,
               first_value(j.id) OVER (
                   PARTITION BY j.dedup_key ORDER BY length(j.description) DESC, j.id
               ) AS canon
        FROM job j
        WHERE j.status = 'open'
    ),
    decided AS (
        SELECT g.id,
               CASE WHEN g.id = g.canon THEN NULL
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


def _rekey(expression: str, backfill: str) -> None:
    op.execute(
        "ALTER TABLE job DROP COLUMN dedup_key,"
        f" ADD COLUMN dedup_key text GENERATED ALWAYS AS ({expression}) STORED"
    )
    op.execute("CREATE INDEX job_dedup_key ON job (dedup_key) WHERE status = 'open'")
    # Also repairs assignments left by the earlier lock-ordering race.
    op.execute("UPDATE job SET canonical_job_id = NULL WHERE canonical_job_id IS NOT NULL")
    op.execute(backfill)


def upgrade() -> None:
    _rekey(DEDUP_KEY, BACKFILL_CANONICAL)


def downgrade() -> None:
    _rekey(OLD_DEDUP_KEY, OLD_BACKFILL_CANONICAL)
