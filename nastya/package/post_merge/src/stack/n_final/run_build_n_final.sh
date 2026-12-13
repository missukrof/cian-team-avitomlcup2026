#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$HERE/../../../.." && pwd)"
REPO="$(cd "$PKG/../.." && pwd)"
OUT="${1:?usage: run_build_n_final.sh <out_dir>}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
PY="${PY:-python3}"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:-$REPO/..}"; ARTIFACTS_ROOT="$(cd "$ARTIFACTS_ROOT" && pwd)"; export ARTIFACTS_ROOT
NASTYA_ART="${NASTYA_ART:-$ARTIFACTS_ROOT/nastya/package}"; export NASTYA_ART
"$PY" -B -I "$HERE/build_n_final.py" "$OUT" 2>&1 | tee "$OUT/build.log"
"$PY" -B -I "$HERE/write_n_final.py" "$OUT" "$OUT" 2>&1 | tee "$OUT/write.log"
