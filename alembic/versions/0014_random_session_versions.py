"""accounts start at a random session version; cvs of vanished accounts are deleted

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-30
"""

from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A restore or a 0011 down/up issues ids again. The app now starts every account at a random
    # version, so an earlier account's cookie never names the next one; without a default an
    # insert that forgets the version fails instead of falling back to 0.
    op.execute(
        "ALTER TABLE users ALTER COLUMN session_version DROP DEFAULT,"
        " ALTER COLUMN session_version TYPE bigint"
    )
    op.execute(
        "DELETE FROM cv WHERE owner_id LIKE 'user:%'"
        " AND NOT EXISTS (SELECT 1 FROM users WHERE cv.owner_id = 'user:' || users.id)"
    )


def downgrade() -> None:
    op.execute(
        "ALTER TABLE users"
        " ALTER COLUMN session_version TYPE integer"
        " USING (session_version % 1073741824)::integer,"
        " ALTER COLUMN session_version SET DEFAULT 0"
    )
