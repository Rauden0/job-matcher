"""listing completeness per ingestor search (scope) instead of per shared source key

Revision ID: 0013
Revises: 0012
Create Date: 2026-11-30
"""

from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE listing_scope (
            source_id   smallint NOT NULL REFERENCES source(id) ON DELETE CASCADE,
            scope       text NOT NULL,
            crawled_at  timestamptz,
            applied_at  timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (source_id, scope)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE job_listing (
            source_id       smallint NOT NULL REFERENCES source(id) ON DELETE CASCADE,
            scope           text NOT NULL,
            external_id     text NOT NULL,
            last_listed_at  timestamptz NOT NULL,
            PRIMARY KEY (source_id, scope, external_id)
        )
        """
    )
    op.execute("CREATE INDEX job_listing_job ON job_listing (source_id, external_id)")
    # Open jobs start as listed by the scope old senders imply (the source key), so the first
    # listing of a narrower scope does not close them. Those rows lapse after
    # JOB_MAX_UNSEEN_DAYS unless such a sender lists the job again.
    op.execute(
        """
        INSERT INTO job_listing (source_id, scope, external_id, last_listed_at)
        SELECT j.source_id, s.company, j.external_id, j.last_seen_at
        FROM job j JOIN source s ON s.id = j.source_id
        WHERE j.status = 'open'
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE job_listing, listing_scope")
