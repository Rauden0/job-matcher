import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2] / "src" / "jobmatcher"


def imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {name for name in names if name.split(".")[0] == "jobmatcher"}


def modules(layer: str) -> list[Path]:
    package = ROOT / layer
    return sorted(package.rglob("*.py")) if package.is_dir() else [ROOT / f"{layer}.py"]


@pytest.mark.parametrize("layer", ["db", "search", "cv", "agent", "skills", "heuristics"])
def test_layers_below_ingest_and_api_import_neither(layer: str) -> None:
    found = {
        (path.name, name)
        for path in modules(layer)
        for name in imports(path)
        if name.split(".")[1] in ("ingest", "api")
    }
    assert modules(layer)
    assert not found


@pytest.mark.parametrize("layer", ["skills", "heuristics"])
def test_keyword_extraction_imports_only_domain_and_skills(layer: str) -> None:
    [path] = modules(layer)
    assert {name.split(".")[1] for name in imports(path)} <= {"domain", "skills"}
