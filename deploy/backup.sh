#!/usr/bin/env bash
# Nightly pg_dump of one CI-deployed stack, run from its directory (/opt/job-matcher/<env>,
# deploy/jobmatcher-backup@.service), and in the same run of job-ingestor's database when
# BACKUP_INGESTOR_DIR names its stack (/opt/job-ingestor/<env>). Each dump is verified, then
# encrypted with age to BACKUP_AGE_RECIPIENT (a public key whose private half is kept off this
# host) and kept BACKUP_KEEP_DAYS (7) here. BACKUP_RSYNC_TARGET (e.g.
# u123@u123.your-storagebox.de:jobmatcher) gets a copy; there, dumps whose name dates them more
# than BACKUP_OFFHOST_KEEP_DAYS (30) back are deleted, and nothing else, so a lost local
# directory never empties the target. BACKUP_PING_URL is fetched after a successful run
# (healthchecks.io style).
set -euo pipefail

recipient=${BACKUP_AGE_RECIPIENT:?set BACKUP_AGE_RECIPIENT to an age public key}
[[ -f docker-compose.yml && -f .env ]] || {
    echo "backup: run from the stack's directory (/opt/job-matcher/<env>)" >&2
    exit 1
}
keep=${BACKUP_KEEP_DAYS:-7}
offhost_keep=${BACKUP_OFFHOST_KEEP_DAYS:-30}
[[ $keep =~ ^[0-9]+$ && $offhost_keep =~ ^[0-9]+$ ]] && ((offhost_keep > keep)) || {
    echo "backup: BACKUP_OFFHOST_KEEP_DAYS ($offhost_keep) must be more days than BACKUP_KEEP_DAYS ($keep)" >&2
    exit 1
}
# IMAGE and IMAGE_TAG exist only in CI's deploy session; exec on a database never uses them.
export IMAGE=${IMAGE:-unused} IMAGE_TAG=${IMAGE_TAG:-unused}
dir=${BACKUP_DIR:-/var/backups/jobmatcher/$(basename "$PWD")}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
ssh_command="ssh -o BatchMode=yes"
mkdir -p "$dir"
umask 077
trap 'rm -f "$dir"/*.partial' EXIT

# dump <name> <stack directory> <service> <database, also its user>
dump() {
    local file=$dir/$1-$stamp.dump
    (cd "$2" && docker compose exec -T "$3" pg_dump -U "$4" -Fc "$4") >"$file.partial"
    (cd "$2" && docker compose exec -T "$3" pg_restore --list) <"$file.partial" >/dev/null
    age --encrypt --recipient "$recipient" --output "$file.age.partial" "$file.partial"
    rm "$file.partial"
    mv "$file.age.partial" "$file.age"
    echo "backup: $file.age ($(du -h "$file.age" | cut -f1))"
}

# Deletes the off-host dumps named before the off-host window began, by their names only.
prune_offhost() {
    local cutoff listing name empty old=()
    local dated='^[a-z]+-([0-9]{8}T[0-9]{6}Z)\.dump\.age$'
    cutoff=$(date -u -d "$offhost_keep days ago" +%Y%m%dT%H%M%SZ)
    listing=$(rsync --list-only -e "$ssh_command" "$BACKUP_RSYNC_TARGET/")
    while read -r name; do
        if [[ $name =~ $dated ]] && [[ ${BASH_REMATCH[1]} < "$cutoff" ]]; then
            old+=("$name")
        fi
    done < <(awk '{ print $NF }' <<<"$listing")
    ((${#old[@]})) || return 0
    empty=$(mktemp -d)
    rsync -r --delete --include-from=<(printf '%s\n' "${old[@]}") --exclude='*' \
        -e "$ssh_command" "$empty/" "$BACKUP_RSYNC_TARGET/"
    rmdir "$empty"
    echo "backup: deleted ${#old[@]} off-host dumps older than $offhost_keep days"
}

dump jobmatcher . db jobmatcher
if [[ -n ${BACKUP_INGESTOR_DIR:-} ]]; then
    dump ingestor "$BACKUP_INGESTOR_DIR" postgres ingestor
fi
find "$dir" -name '*.dump.age' -mtime "+$keep" -delete
find "$dir" -name '*.dump' -mtime "+$keep" -delete

if [[ -n ${BACKUP_RSYNC_TARGET:-} ]]; then
    rsync -a --exclude '*.partial' -e "$ssh_command" "$dir/" "$BACKUP_RSYNC_TARGET/"
    prune_offhost
fi
if [[ -n ${BACKUP_PING_URL:-} ]]; then
    curl -fsS -m 10 --retry 3 -o /dev/null "$BACKUP_PING_URL"
fi
