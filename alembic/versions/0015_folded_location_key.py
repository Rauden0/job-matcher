"""city filter searches a folded office city and location: Prague finds Praha, Plzen finds Plzeň

Revision ID: 0015
Revises: 0014
Create Date: 2026-11-30
"""

from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None

LOCATION_KEY = (
    "lower(public.immutable_unaccent("
    "coalesce(office_city, '') || ' | ' || coalesce(location_raw, '')))"
)


def upgrade() -> None:
    op.execute(
        f"ALTER TABLE job ADD COLUMN location_key text GENERATED ALWAYS AS ({LOCATION_KEY}) STORED"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE job DROP COLUMN location_key")
