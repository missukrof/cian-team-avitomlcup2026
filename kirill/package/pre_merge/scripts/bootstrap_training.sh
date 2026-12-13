#!/usr/bin/env bash
# Install dependencies and the editable source only. Never starts a trainer.
set -euo pipefail
TASK_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${AVITO_TRAINING_ENV:?Set AVITO_TRAINING_ENV to a NEW isolated environment path}"
TASK_PYTHON="${PYTHON:-python3.10}"
if [[ -e "$AVITO_TRAINING_ENV" ]]; then
  echo "Environment already exists; inspect it instead of overwriting it." >&2
  exit 1
fi
"$TASK_PYTHON" -I -m venv "$AVITO_TRAINING_ENV"
"$AVITO_TRAINING_ENV/bin/python" -I -m pip install -r "$TASK_REPO_ROOT/requirements-training-resolved.lock"
"$AVITO_TRAINING_ENV/bin/python" -I -m pip install --no-deps -e "$TASK_REPO_ROOT"
"$AVITO_TRAINING_ENV/bin/python" -I -m pip check
