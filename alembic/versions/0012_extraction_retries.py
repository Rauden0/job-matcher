"""bounded automatic retries of failed llm extractions

Revision ID: 0012
Revises: 0011
Create Date: 2026-11-28
"""

from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE job
            ADD COLUMN extraction_attempts smallint NOT NULL DEFAULT 0,
            ADD COLUMN extraction_retry_at timestamptz
        """
    )
    # Jobs that already failed have used their first attempt.
    op.execute(
        "UPDATE job SET extraction_attempts = 1"
        " WHERE extraction_status IN ('fallback', 'batch_failed')"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE job DROP COLUMN extraction_retry_at, DROP COLUMN extraction_attempts")
