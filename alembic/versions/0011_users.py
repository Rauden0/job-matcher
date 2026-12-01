"""users signed in with google or github

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-28
"""

from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE users (
            id               bigserial PRIMARY KEY,
            provider         text NOT NULL,
            subject          text NOT NULL,
            email            text,
            name             text,
            avatar_url       text,
            session_version  integer NOT NULL DEFAULT 0,
            created_at       timestamptz NOT NULL DEFAULT now(),
            last_login_at    timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT users_provider_subject UNIQUE (provider, subject)
        )
        """
    )


def downgrade() -> None:
    # The accounts go, so their CVs go too; a later upgrade issues the same ids again.
    op.execute("DELETE FROM cv WHERE owner_id LIKE 'user:%'")
    op.execute("DROP TABLE users")
