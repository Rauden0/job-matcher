import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
UNREACHABLE = "postgresql+asyncpg://jobmatcher:jobmatcher@127.0.0.1:9/jobmatcher_test"


def run_with_database_test(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "conftest.py").write_text((ROOT / "tests" / "conftest.py").read_text("utf-8"))
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nasyncio_mode = auto\nasyncio_default_fixture_loop_scope = function\n"
    )
    (tmp_path / "test_db.py").write_text(
        "async def test_needs_the_database(sessionmaker):\n    pass\n"
    )
    inherited = {k: v for k, v in os.environ.items() if k not in {"CI", "REQUIRE_DB"}}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
        cwd=tmp_path,
        env={
            **inherited,
            "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), inherited.get("PYTHONPATH", "")]),
            "TEST_DATABASE_URL": UNREACHABLE,
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_an_unreachable_database_skips_outside_ci(tmp_path: Path) -> None:
    result = run_with_database_test(tmp_path)
    assert result.returncode == 0, result.stdout
    assert "1 skipped" in result.stdout


def test_an_unreachable_database_fails_in_ci(tmp_path: Path) -> None:
    result = run_with_database_test(tmp_path, CI="true")
    assert result.returncode == 1, result.stdout
    assert "1 error" in result.stdout
    assert "CI or REQUIRE_DB=1 needs it" in result.stdout
