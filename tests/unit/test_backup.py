import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "deploy" / "backup.sh"
BASH = shutil.which("bash")
STUBS = {
    # pg_dump prints which stack it dumped; pg_restore --list reads the dump and succeeds.
    "docker": """
        echo "docker $* in $(basename "$PWD")" >>"$CALLS"
        case "$*" in
            *pg_dump*) echo "dump of $(basename "$PWD")" ;;
            *pg_restore*) cat >/dev/null ;;
        esac
    """,
    # age --encrypt --recipient <key> --output <file> <input>
    "age": 'cp "$6" "$5"',
    # --list-only prints LISTING; any other call is recorded with its include file.
    "rsync": """
        case "$*" in
            *--list-only*) cat "$LISTING" ;;
            *)
                echo "rsync $*" >>"$CALLS"
                for arg in "$@"; do
                    case "$arg" in --include-from=*) cat "${arg#--include-from=}" >>"$CALLS" ;; esac
                done
                ;;
        esac
    """,
}

pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


def name(prefix: str, days_ago: float) -> str:
    stamp = (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}.dump.age"


def listing(*names: str) -> str:
    rows = ["drwx------          4,096 2026/11/30 03:30:00 ."]
    rows += [f"-rw-------      1,234,567 2026/11/30 03:30:00 {n}" for n in names]
    return "\n".join(rows) + "\n"


def stack(path: Path) -> Path:
    path.mkdir()
    (path / "docker-compose.yml").write_text("services: {}\n")
    (path / ".env").write_text("")
    return path


def run(tmp_path: Path, remote: str, **env: str) -> tuple[subprocess.CompletedProcess[str], str]:
    assert BASH is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool, body in STUBS.items():
        (bin_dir / tool).write_text(f"#!/usr/bin/env bash\nset -eu\n{body}\n", newline="\n")
        (bin_dir / tool).chmod(0o755)
    (tmp_path / "listing").write_text(remote, newline="\n")
    calls = tmp_path / "calls"
    calls.touch()
    tools = os.pathsep.join([str(bin_dir), str(Path(BASH).parent), os.environ["PATH"]])
    result = subprocess.run(
        [BASH, str(SCRIPT)],
        cwd=stack(tmp_path / "production"),
        env={
            **os.environ,
            "PATH": tools,
            "CALLS": calls.as_posix(),
            "LISTING": (tmp_path / "listing").as_posix(),
            "BACKUP_DIR": (tmp_path / "backups").as_posix(),
            "BACKUP_AGE_RECIPIENT": "age1test",
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, calls.read_text()


def test_both_databases_are_dumped_encrypted_and_old_offhost_dumps_pruned(tmp_path: Path) -> None:
    expired = [name("jobmatcher", 40), name("ingestor", 31)]
    kept = [name("jobmatcher", 29), name("ingestor", 2)]
    stack(tmp_path / "ingestor")

    result, calls = run(
        tmp_path,
        listing(*expired, *kept, "notes.txt"),
        BACKUP_INGESTOR_DIR=(tmp_path / "ingestor").as_posix(),
        BACKUP_RSYNC_TARGET="u1@box:jobmatcher-production",
    )

    assert result.returncode == 0, result.stderr
    dumps = sorted(p.name.split("-")[0] for p in (tmp_path / "backups").iterdir())
    assert dumps == ["ingestor", "jobmatcher"]
    assert not list((tmp_path / "backups").glob("*.partial"))
    assert "pg_dump -U jobmatcher -Fc jobmatcher in production" in calls
    assert "pg_dump -U ingestor -Fc ingestor in ingestor" in calls
    copy, prune = [line for line in calls.splitlines() if line.startswith("rsync ")]
    assert "--delete" not in copy
    assert "--delete" in prune and prune.endswith(" u1@box:jobmatcher-production/")
    pruned = calls.split(prune, 1)[1].split()
    assert pruned == expired


def test_nothing_is_deleted_off_host_while_every_dump_is_recent(tmp_path: Path) -> None:
    result, calls = run(
        tmp_path,
        listing(name("jobmatcher", 1), name("jobmatcher", 29.9)),
        BACKUP_RSYNC_TARGET="u1@box:jobmatcher-production",
    )
    assert result.returncode == 0, result.stderr
    assert [line for line in calls.splitlines() if "--delete" in line] == []
    assert "ingestor" not in calls


def test_an_offhost_window_shorter_than_the_local_one_is_refused(tmp_path: Path) -> None:
    result, calls = run(tmp_path, listing(), BACKUP_KEEP_DAYS="7", BACKUP_OFFHOST_KEEP_DAYS="7")
    assert result.returncode == 1
    assert "BACKUP_OFFHOST_KEEP_DAYS" in result.stderr
    assert calls == ""
