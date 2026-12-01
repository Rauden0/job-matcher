"""index version counter bumped in every transaction that changes the job index

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-28
"""

from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE index_version (
            id       boolean PRIMARY KEY DEFAULT true CHECK (id),
            version  bigint NOT NULL
        )
        """
    )
    op.execute("INSERT INTO index_version (version) SELECT coalesce(max(id), 0) FROM outbox")


def downgrade() -> None:
    op.execute("DROP TABLE index_version")
