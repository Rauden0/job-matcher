"""llm_usage.estimated marks the rows charged at an estimate because the provider reported no
usage: calls cancelled before their answer, attempts Groq rejected with tool_use_failed

Revision ID: 0023
Revises: 0022
Create Date: 2026-12-01
"""

from alembic import op

revision = "0023"
down_revision = "0022"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE llm_usage ADD COLUMN estimated boolean NOT NULL DEFAULT false")


def downgrade() -> None:
    op.execute("ALTER TABLE llm_usage DROP COLUMN estimated")
