-- Run on a restored database once it is migrated. The runbook (deploy/README.md, Restore) first
-- fills restore_kept_cv (cv ids) and restore_kept_account (provider, subject) from the
-- database the restore replaced. A restored CV or account missing there was deleted after the
-- dump, by its owner or by retention, so it is deleted again. Unless the replaced database
-- shares a CV or an account with the dump (a new server's does not), nothing is deleted.
-- Either way every session ends: the dump undid the logouts made after it.
BEGIN;

DO $$
DECLARE
    cvs bigint;
    accounts bigint;
BEGIN
    IF NOT EXISTS (SELECT FROM cv JOIN restore_kept_cv USING (id))
        AND NOT EXISTS (SELECT FROM users JOIN restore_kept_account USING (provider, subject))
    THEN
        RAISE NOTICE 'the replaced database shares no CV or account with the dump: no erasures replayed';
        RETURN;
    END IF;
    DELETE FROM cv c WHERE NOT EXISTS (SELECT FROM restore_kept_cv k WHERE k.id = c.id);
    GET DIAGNOSTICS cvs = ROW_COUNT;
    DELETE FROM users u
    WHERE NOT EXISTS (
        SELECT FROM restore_kept_account k WHERE k.provider = u.provider AND k.subject = u.subject
    );
    GET DIAGNOSTICS accounts = ROW_COUNT;
    RAISE NOTICE 'erasures replayed: % CVs and % accounts deleted again', cvs, accounts;
END
$$;

UPDATE users SET session_version = (random() * 4e18)::bigint;
DROP TABLE restore_kept_cv, restore_kept_account;

COMMIT;
