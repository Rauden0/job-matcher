from pathlib import Path
from typing import Any

import yaml

WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "ci.yml"


def shell(workflow: dict[str, Any], job: dict[str, Any], step: dict[str, Any]) -> str | None:
    for scope in (
        step,
        job.get("defaults", {}).get("run", {}),
        workflow.get("defaults", {}).get("run", {}),
    ):
        if "shell" in scope:
            return str(scope["shell"])
    return None


def test_every_piped_step_fails_when_a_command_before_the_pipe_fails() -> None:
    """GitHub's implicit bash runs `bash -e {0}`; only `shell: bash` adds pipefail, without
    which `gate | tee` passes whatever the gate says."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    piped = {
        (name, step.get("name", step["run"])): shell(workflow, job, step)
        for name, job in workflow["jobs"].items()
        for step in job["steps"]
        if "|" in step.get("run", "") and shell(workflow, job, step) != "cmd"
    }
    assert len(piped) >= 3
    assert set(piped.values()) == {"bash"}, piped
