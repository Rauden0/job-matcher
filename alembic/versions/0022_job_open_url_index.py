"""index for the open, canonical jobs at a cited URL, which every cached chat answer is
checked against

Revision ID: 0022
Revises: 0021
Create Date: 2026-11-30
"""

from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX job_open_url ON job USING hash (url)"
        " WHERE status = 'open' AND canonical_job_id IS NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX job_open_url")
