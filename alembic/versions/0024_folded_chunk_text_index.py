from alembic import op

revision = "0024"
down_revision = "0023"
branch_labels = None
depends_on = None


# Deal-breakers (`exclude` on /jobs/search) drop every job with a chunk that has the term, in
# text folded by case and accents. Builds over every chunk; writes to job_chunk wait for it,
# searches do not.
def upgrade() -> None:
    op.execute(
        "CREATE INDEX job_chunk_folded_tsv ON job_chunk USING gin"
        " (to_tsvector('simple'::regconfig, public.immutable_unaccent(content)))"
    )


def downgrade() -> None:
    op.execute("DROP INDEX job_chunk_folded_tsv")
