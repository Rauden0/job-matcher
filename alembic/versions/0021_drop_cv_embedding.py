"""drop cv.embedding, which nothing read

Revision ID: 0021
Revises: 0020
Create Date: 2026-11-30
"""

from alembic import op

revision = "0021"
down_revision = "0020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE cv DROP COLUMN embedding")


def downgrade() -> None:
    # The vectors are gone; earlier code only needs the column to take new ones.
    op.execute(
        "ALTER TABLE cv ADD COLUMN embedding vector(384) NOT NULL"
        " DEFAULT array_fill(0::real, ARRAY[384])::vector(384)"
    )
    op.execute("ALTER TABLE cv ALTER COLUMN embedding DROP DEFAULT")
