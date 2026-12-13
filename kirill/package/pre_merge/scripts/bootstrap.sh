#!/usr/bin/env bash
set -euo pipefail
TASK_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_PYTHON="${PYTHON:-python3.10}"
"$TASK_PYTHON" -m venv "$TASK_REPO_ROOT/.venv"
"$TASK_REPO_ROOT/.venv/bin/python" -m pip install --index-url https://pypi.org/simple -r "$TASK_REPO_ROOT/requirements.lock"
"$TASK_REPO_ROOT/.venv/bin/python" -m pip install --no-deps --no-build-isolation -e "$TASK_REPO_ROOT"
