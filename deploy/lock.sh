#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

common=(--generate-hashes --python-version 3.12 --python-platform x86_64-manylinux_2_28
    --no-emit-package jobmatcher --custom-compile-command deploy/lock.sh --quiet)
[[ -z ${UPGRADE:-} ]] || common+=(--upgrade)

uv pip compile pyproject.toml "${common[@]}" --overrides deploy/torch-cpu.txt \
    --extra llm --extra embeddings --extra otel --extra mcp --extra metrics -o requirements.lock
uv pip compile pyproject.toml "${common[@]}" --extra dev --extra llm --extra mcp \
    -o requirements-dev.lock
