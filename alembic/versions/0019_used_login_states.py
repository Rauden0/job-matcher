"""used OAuth states shared by replicas, so a pending login works once on any of them

Revision ID: 0019
Revises: 0018
Create Date: 2026-11-30
"""

from alembic import op

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE used_login_state (
            state_hash  bytea PRIMARY KEY,
            expires_at  timestamptz NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX used_login_state_expires ON used_login_state (expires_at)")


def downgrade() -> None:
    op.execute("DROP TABLE used_login_state")
