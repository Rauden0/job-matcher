"""jobs of a submitted extraction batch are stored until applied, so a restart resumes the batch

Revision ID: 0017
Revises: 0016
Create Date: 2026-11-30
"""

from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE extraction_batch_job (
            batch_id      text NOT NULL,
            job_id        bigint NOT NULL REFERENCES job (id) ON DELETE CASCADE,
            content_hash  bytea NOT NULL,
            model         text NOT NULL,
            submitted_at  timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (batch_id, job_id)
        )
        """
    )
    op.execute("CREATE INDEX extraction_batch_job_job ON extraction_batch_job (job_id)")


def downgrade() -> None:
    op.execute("DROP TABLE extraction_batch_job")
