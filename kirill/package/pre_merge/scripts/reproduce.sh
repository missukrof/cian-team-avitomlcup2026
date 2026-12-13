#!/usr/bin/env bash
set -euo pipefail
TASK_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_REPO_ROOT"
TASK_TARGET="${1:-best}"
TASK_OUTPUT="${2:-outputs/reproduced_${TASK_TARGET}_$(date -u +%Y%m%dT%H%M%SZ).parquet}"
exec "$TASK_REPO_ROOT/.venv/bin/python" -m avito_repro.cli reproduce --target "$TASK_TARGET" --output "$TASK_OUTPUT"
