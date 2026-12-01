# Deploying job-matcher

Same model as job-ingestor and job-matcher-web:

```
pull request        → check (ruff, migrations, pytest with pgvector), retrieval-eval → image (built, not pushed)
push dev            → check, retrieval-eval → image ghcr.io/<owner>/job-matcher:<sha>
push release/x.y    → check, retrieval-eval → image → deploy-local: staging on the jobs-local runner
push main           → check, retrieval-eval → image → production, only when PRODUCTION_TARGET is set
```

| Branch | `PRODUCTION_TARGET` | Job | GitHub environment | Where |
|---|---|---|---|---|
| `release/*` | any | `deploy-local` | `staging` | the machine with the self-hosted runner labelled `jobs-local`, in `<LOCAL_DEPLOY_ROOT>\job-matcher\staging` |
| `main` | unset or empty | none | | nothing is deployed |
| `main` | `local` | `deploy-local` | `production` | the `jobs-local` machine, in `<LOCAL_DEPLOY_ROOT>\job-matcher\production` |
| `main` | `vps` | `deploy` | `production` | the VPS over SSH, in `/opt/job-matcher/production` |

`PRODUCTION_TARGET` is a repository variable, and it does not exist yet: for now only staging
is deployed. Any value other than `local` or `vps` deploys nothing either. `dev` and pull
requests never deploy. See "Switching production on" under GitHub.

The gate before production is the merge to `main` plus that variable. Required reviewers on the
`production` environment, which would hold each deploy until someone approves it, are not
available on a private repository without GitHub Enterprise.

A deploy job first checks its settings and stops with the names of what is missing: the
`DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY` and `DEPLOY_KNOWN_HOSTS` secrets for `deploy`,
the `LOCAL_DEPLOY_ROOT` variable and the `.env` in the deploy directory for `deploy-local`. It
then copies `deploy/docker-compose.yml`, the monitoring configs and the restore script to the
deploy directory, pulls the image tagged with the commit SHA, runs the migrations
(`docker compose run --rm migrate`) and restarts the services, waiting up to 5 minutes for
them to be healthy. `deploy-local` dumps the database before it migrates (see Backups).

- **One at a time**: each environment has one deploy at a time (concurrency groups
  `deploy-production` and `deploy-staging`). A newer deploy waits for the running one and never
  cancels it; of several waiting, only the newest runs.
- **Timeouts**: the pull, migrate and restart step stops after 20 minutes, the whole deploy
  job after 30 (the image is large). A deploy stopped this way can leave the stack half
  restarted: check `docker compose ps` in the deploy directory and re-run the job. A push waits
  in the queue while the `jobs-local` runner is offline, and GitHub cancels it after 24 hours.

## RabbitMQ

This stack owns RabbitMQ for both services. It joins the external network `jobs-<env>`
under the alias `rabbitmq`. `RABBITMQ_USER` is the broker's administrator, and only this stack
uses it (the outbox relay's `AMQP_URL`). job-ingestor's planner, crawler and repeater connect to
`amqp://ingestor:...@rabbitmq:5672/` as a user of their own, `ingestor`, which may use only
job-ingestor's exchanges and queues, and declare their queues themselves (job-matcher declares
only the `jobs` exchange). Deploy job-matcher first so the broker exists, then create that user
once per environment, here in `/opt/job-matcher/<env>`, with the commands under "RabbitMQ user"
in job-ingestor's `deploy/README.md`; run its `set_permissions` line again when job-ingestor
gains an exchange or a queue. The broker's node name is fixed
(`hostname: rabbitmq`), so its queues survive a recreate; a stack deployed before that switches
to an empty node once, so drain it first.

### Upgrading from 3.13 to 4.x

Both compose files pin `rabbitmq:3.13-management` by digest. The node is `rabbit@rabbitmq` and
keeps its data in the `rabbitmq` volume. job-ingestor's CI runs its integration tests against
the same digest and against `rabbitmq:4-management`. 3.13 has had no community support since
September 2024; 4.4 has it until July 2027.

3.13 upgrades in place only to 4.0, 4.1 or 4.2, and 4.3 and 4.4 need 4.2 first. So the move is
two upgrades: 3.13 to 4.2, then 4.2 to 4.4. RabbitMQ does not support downgrades, so the
rollback is a copy of the volume taken before each upgrade.

What changes for the queues job-ingestor declares:

- **Delivery limit.** From 4.0 a quorum queue without a limit gets 20. The work queues
  `ingestor.crawl.requested`, `repeater.job.discovered` and `repeater.source.crawled` are quorum
  queues. job-ingestor declares them with `x-delivery-limit` (its `DELIVERY_LIMIT`, 20), and the
  `job-ingestor-delivery-limit` policy from its `deploy/README.md` limits older ones to 20. With
  both in place nothing changes, and the policy can stay. A work queue with neither starts
  dead-lettering after 20 deliveries.
- **Classic queue storage v1.** 4.0 removed it except for the conversion to v2, which a 4.x node
  runs when it starts. 4.3 removes v1 completely. The `.retry.<n>` and `.dlq` queues are classic
  queues on v1, the 3.13 default, so the first start on 4.2 converts them.
- **Transient non-exclusive queues.** Deprecated, and rejected by default from 4.3. Every queue
  here is durable, so nothing changes.
- **Requeue by nack.** From 4.3 a `basic.nack` with requeue no longer counts towards the
  delivery limit; `basic.reject` still does. job-ingestor's crawler and repeater nack with
  requeue only when they cannot publish a retry, a hand-back or a dead letter. On 4.4 such a
  message is redelivered until a publish works, instead of going to its DLQ after 20
  deliveries.
- **Metadata store.** 4.3 removes Mnesia and needs Khepri (the `khepri_db` feature flag). A node
  upgraded to 4.2 keeps Mnesia until the flag is enabled. Never enable it on 3.13: a 3.13 node
  with Khepri cannot be upgraded in place.
- **No effect here.** 4.0 stops reading an `x-death` header that a client publishes; job-ingestor
  counts attempts in its own `x-attempt` header. Classic queue mirroring is gone; this is one
  node without a mirroring policy. 4.3 denies global QoS; the crawler and the repeater set a
  per-consumer prefetch. 4.1 needs a client that sets `frame_max` to use at least 8192; neither
  service sets it, and aiormq takes the server's value. The 4.x image still reads
  `RABBITMQ_DEFAULT_USER` and `RABBITMQ_DEFAULT_PASS`, and the health check's
  `check_port_connectivity` still exists.

Preconditions, on 3.13, in `/opt/job-matcher/<env>`:

```bash
export IMAGE=unused IMAGE_TAG=unused     # only the app services use them
docker compose exec rabbitmq rabbitmqctl eval 'node().'     # must print rabbit@rabbitmq
docker compose exec rabbitmq rabbitmqctl enable_feature_flag all
docker compose exec rabbitmq rabbitmqctl list_feature_flags name state stability   # every stable flag enabled
docker compose exec rabbitmq rabbitmq-diagnostics check_if_any_deprecated_features_are_used
docker compose exec rabbitmq rabbitmqctl list_queues name type messages > queues-before.txt
```

The queues do not have to be empty: an in-place upgrade keeps the node and its messages.
job-ingestor stays stopped until the new version checks out, so a rollback loses nothing.

Steps, on staging first, then production:

1. Stop job-ingestor: `docker compose stop` in `/opt/job-ingestor/<env>`.
2. Stop the broker and copy its volume (RabbitMQ advises a backup of the data directory before
   every upgrade):

   ```bash
   docker compose stop rabbitmq
   docker compose run --rm --no-deps -v "$PWD:/backup" --entrypoint tar rabbitmq \
     czf /backup/rabbitmq-3.13.tgz -C /var/lib/rabbitmq .
   ```

3. Deploy a release that pins `rabbitmq:4.2-management` by digest in both compose files, and
   move job-ingestor's CI pin with it. The deploy starts the broker on the same node and volume.
4. Check that `list_queues name type messages` matches `queues-before.txt` and that
   `check_if_any_deprecated_features_are_used` passes. Then start job-ingestor and check that
   its work queues have consumers again: `rabbitmqctl list_queues name consumers messages`.
5. On 4.2, run `rabbitmqctl enable_feature_flag all` and
   `rabbitmqctl enable_feature_flag khepri_db`.
6. Repeat steps 1 to 4 with `rabbitmq:4.4-management` and a copy named `rabbitmq-4.2.tgz`, then
   run `rabbitmqctl enable_feature_flag all` once more.

Rollback, while job-ingestor is still stopped: put the copy back, then deploy the previous pin
again (revert the pin, or re-run the previous release's deploy job).

```bash
docker compose stop rabbitmq
docker compose run --rm --no-deps -v "$PWD:/backup" --entrypoint sh rabbitmq -c \
  'find /var/lib/rabbitmq -mindepth 1 -delete && tar xzf /backup/rabbitmq-3.13.tgz -C /var/lib/rabbitmq'
```

Once job-ingestor has run on the new version, a rollback loses what it published since.
Dependabot watches both compose files but ignores minor and major `rabbitmq` updates
(`.github/dependabot.yml`); it still proposes a new digest of the pinned tag, which stays on the
same minor version. Change the tag only as one of these steps.

## Server

Each environment's `jobs-<env>` network, on the host that runs it: staging on the `jobs-local`
machine, production there with `PRODUCTION_TARGET=local` or on the VPS with `vps`. Skip what
job-ingestor or job-matcher-web already created:

```bash
docker network create --subnet 172.31.10.0/24 --ip-range 172.31.10.128/25 jobs-staging
docker network create --subnet 172.31.20.0/24 --ip-range 172.31.20.128/25 jobs-production
```

On the VPS (`PRODUCTION_TARGET=vps`), as root, after installing Docker and creating the
`deploy` user as described in job-ingestor's `deploy/README.md`:

```bash
mkdir -p /opt/job-matcher/production
chown -R deploy:deploy /opt/job-matcher
```

The fixed subnet keeps the low addresses out of the dynamic range, so job-matcher-web's
container can hold `WEB_PROXY_IP` (staging `172.31.10.10`, production `172.31.20.10`). The API
trusts `X-Forwarded-For` only from that address (`FORWARDED_ALLOW_IPS`); the compose file
refuses to start without `WEB_PROXY_IP` in `.env`.

A network created earlier without `--subnet` has to be recreated once, with every stack on it
stopped (job-matcher, job-ingestor, job-matcher-web):

```bash
cd <LOCAL_DEPLOY_ROOT>/job-matcher/staging && docker compose down   # likewise the other two stacks
docker network rm jobs-staging
docker network create --subnet 172.31.10.0/24 --ip-range 172.31.10.128/25 jobs-staging
docker compose up -d                                   # job-matcher first, it owns RabbitMQ
```

Create the `.env` of each environment from [`.env.example`](.env.example) in its deploy
directory (`<LOCAL_DEPLOY_ROOT>\job-matcher\<env>` on the `jobs-local` machine,
`/opt/job-matcher/production` on the VPS); `deploy-local` stops when it is missing. Without a
GPU use the hosted LLM settings it contains; with an NVIDIA GPU set
`COMPOSE_PROFILES=ollama,sync` and point `LLM_BASE_URL` at `http://ollama:11434/v1`.

Generate `INGEST_TOKEN` and `SESSION_SECRET` (32+ characters each); the API refuses to start
without them. job-ingestor's repeater needs the same `INGEST_TOKEN` as its
`JOBMATCHER_INGEST_TOKEN`. Rotating `SESSION_SECRET` ends every session (and with it access to
uploaded CVs).

The API, the RabbitMQ management UI and Prometheus listen on `127.0.0.1` only; use an SSH
tunnel.

Monitoring: set `METRICS_TOKEN` (32+ characters), which the stack's Prometheus uses to scrape
the API. In production also add `alerts` to `COMPOSE_PROFILES` and set `ALERT_PING_URL` to a
heartbeat check that mails you when the pings stop. CI copies `prometheus.yml`,
`alerts.yml` and `alertmanager.yml` next to the compose file on every deploy.

The containers are hardened like the local stack: images
pinned by digest, `no-new-privileges`, no Linux capabilities except what the Postgres and
RabbitMQ entrypoints need, read-only app containers under an init process, log rotation, and
each app service gets only the secrets it uses (only the API has `SESSION_SECRET` and
`INGEST_TOKEN`). On a host whose kernel and runc refuse every exec under `no-new-privileges`,
set `NO_NEW_PRIVILEGES=false` in `.env`.


## GitHub

In **Settings → Secrets and variables → Actions → Variables**, keep `LOCAL_DEPLOY_ROOT`, the
folder on the `jobs-local` machine that holds `job-matcher\<env>\`, and delete `LOCAL_DEPLOY`:
nothing reads it any more. The self-hosted Windows runner for this repository has the label
`jobs-local`. Staging needs no secrets.

### Switching production on

1. Prepare the target, as below.
2. Set the repository variable `PRODUCTION_TARGET` to `local` or `vps`, the same value as in
   job-ingestor and job-matcher-web: the three production stacks meet on the
   `jobs-production` network, so they run on the same host.
3. Merge into `main` and push. To stop deploying production, delete the variable.

`local`: on the `jobs-local` machine, create `<LOCAL_DEPLOY_ROOT>\job-matcher\production` with
its `.env` and the `jobs-production` network (see Server). Nothing else on GitHub: GitHub
creates the `production` environment on the first deploy. That machine has no systemd, so
`backup.sh` does not run there; production gets a dump before every migration instead (see
Backups).

`vps`: set up the VPS as under Server, with `/opt/job-matcher/production` and its `.env`, and
install `backup.sh` (see Backups). Add the secrets `DEPLOY_HOST`, `DEPLOY_USER`,
`DEPLOY_SSH_KEY` and `DEPLOY_KNOWN_HOSTS` to the `production` environment, with the deployment
branch rule `main`, as in job-ingestor's `deploy/README.md`. On GitHub Free a private
repository has neither: put the secrets in the repository secrets instead, which the job reads
as well.

## Backups

On a server, [`backup.sh`](backup.sh) runs nightly at 03:30 from the systemd template
`jobmatcher-backup@<env>.timer`. It dumps the database (`pg_dump -Fc` in the `db` container)
and, in the same run, job-ingestor's (`BACKUP_INGESTOR_DIR`). It checks each dump with
`pg_restore --list` and encrypts it with [age](https://age-encryption.org) to
`BACKUP_AGE_RECIPIENT`. The dumps stay `BACKUP_KEEP_DAYS` (7) in `/var/backups/jobmatcher/<env>`
and `BACKUP_OFFHOST_KEEP_DAYS` (30) on `BACKUP_RSYNC_TARGET`, if set. Install as root (it needs
`age`, and `rsync` for the off-host copy):

```bash
install -d -o deploy -g deploy -m 700 /var/backups/jobmatcher
install -m 755 deploy/backup.sh /usr/local/bin/jobmatcher-backup
cp deploy/jobmatcher-backup*@.{service,timer} /etc/systemd/system/
systemctl edit jobmatcher-backup@.service    # BACKUP_AGE_RECIPIENT and the optional settings
systemctl daemon-reload && systemctl enable --now jobmatcher-backup@production.timer
```

Make the age key on your own machine and keep its private half off the server:
`age-keygen -o jobmatcher-backup.key`, then `age-keygen -y jobmatcher-backup.key` prints the
public key. CI does not update the installed script or units; reinstall them after they change.

On the Windows runner, `deploy-local` dumps the database before it migrates: `pg_dump -Fc` in
the running `db` container, checked with `pg_restore --list`, saved as
`jobmatcher-<UTC time>-<commit>.dump` in `PREMIGRATE_DUMP_DIR` (`.env`, default
`premigrate-dumps` in the stack directory). It keeps the newest `PREMIGRATE_DUMP_KEEP` (default
5) and deletes older ones. A first deploy, with no database running yet, skips the dump. These
dumps are not encrypted and not copied off the machine.

### Restore

Rehearse on staging first. The dump goes into a freshly created `jobmatcher_restore`, in one
transaction that stops at the first error, and only then replaces `jobmatcher`. A failed
restore leaves the live database as it was. Run the steps in the stack directory. The compose
file needs `IMAGE` and `IMAGE_TAG`, which only CI's deploy sets. CI copies
`restore-erasures.sql` next to the compose file.

```bash
export IMAGE=ghcr.io/<owner>/job-matcher IMAGE_TAG=<deployed commit sha>
apps=$(docker compose config --services | grep -vxE 'db|rabbitmq|ollama')
docker compose stop $apps
psql() { docker compose exec -T db psql -U jobmatcher -v ON_ERROR_STOP=1 "$@"; }

# 1. Restore into a recreated jobmatcher_restore, swap it in, migrate it to the current schema.
psql -d postgres -c 'DROP DATABASE IF EXISTS jobmatcher_restore' \
  -c 'CREATE DATABASE jobmatcher_restore'
age --decrypt -i jobmatcher-backup.key jobmatcher-<time>.dump.age \
  | docker compose exec -T db pg_restore -U jobmatcher -d jobmatcher_restore \
      --single-transaction --exit-on-error
psql -d postgres -c 'ALTER DATABASE jobmatcher RENAME TO jobmatcher_replaced' \
  -c 'ALTER DATABASE jobmatcher_restore RENAME TO jobmatcher'
docker compose run --rm migrate

# 2. Replay erasures: a CV or account the replaced database no longer had was deleted after
#    the dump, so it is deleted again. The script also ends every session (a new
#    session_version for every account), because the dump undid the logouts made after it.
psql -c 'CREATE TABLE restore_kept_cv (id uuid PRIMARY KEY)' \
  -c 'CREATE TABLE restore_kept_account (provider text, subject text, PRIMARY KEY (provider, subject))'
psql -d jobmatcher_replaced -c '\copy (SELECT id FROM cv) TO pstdout' \
  | psql -c '\copy restore_kept_cv FROM pstdin'
psql -d jobmatcher_replaced -c '\copy (SELECT provider, subject FROM users) TO pstdout' \
  | psql -c '\copy restore_kept_account FROM pstdin'
psql <restore-erasures.sql

# 3. Delete what outlived its retention since the dump, start the stack, and drop the
#    replaced database (it holds the erased data) as soon as the site works.
docker compose run --rm retention python -m jobmatcher.retention
docker compose start $apps
psql -d postgres -c 'DROP DATABASE jobmatcher_replaced'
```

On the Windows runner, run the same steps in Git Bash in
`<LOCAL_DEPLOY_ROOT>\job-matcher\<env>`, and feed the dump to `pg_restore` with
`< premigrate-dumps/jobmatcher-<time>-<commit>.dump` instead of `age --decrypt ... |`. To undo a
deploy, restore the dump taken before it with
`IMAGE_TAG` set to the commit deployed before it, and end with
`docker compose up -d --remove-orphans` instead of `docker compose start $apps`.

`restore-erasures.sql` prints how many CVs and accounts it deleted again. It deletes nothing
when the replaced database shares no CV or account with the dump, as on a new server; it still
ends every session. After losing the database itself, erasures made after the newest dump come
back with it; erase those again by hand if users report them. A `jobmatcher_replaced` left by
an earlier restore makes the swap fail; drop it once its erasures are replayed.

job-ingestor sends a posting only when its fingerprint changed, so after a restore forget every
fingerprint; the next crawl of each source sends all its postings again (the `IMAGE` exported
above only satisfies its compose file):

```bash
cd /opt/job-ingestor/<env>
docker compose exec -T postgres psql -U ingestor -v ON_ERROR_STOP=1 -c 'DELETE FROM posting_fingerprint'
```

Its own database (`ingestor-<time>.dump.age`) is restored the same way, in
`/opt/job-ingestor/<env>` with its own `IMAGE` and `IMAGE_TAG`: stop every service but
`postgres`, run step 1 with `postgres`, `ingestor`, `ingestor_restore` and `ingestor_replaced`,
start the services, drop `ingestor_replaced`, and forget the fingerprints as above. It holds no
personal data, so steps 2 and 3 do not apply.

## Stale postings

job-ingestor sends `source.crawled` after every crawl. A complete crawl closes the jobs that it
no longer lists and no other search of the same source lists either (`scope`, see
`contracts/source.crawled.json`). Jobs no crawl has listed for
`JOB_MAX_UNSEEN_DAYS` (default 7) are closed by the
worker's hourly sweep, which covers partial crawls and disabled or failing sources. A closed
job reopens when it is listed again. Search only returns open jobs.
