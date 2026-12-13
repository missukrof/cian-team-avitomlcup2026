#!/usr/bin/env bash
set -euo pipefail
: "${DATA:?competition folder with train / val / test}"
: "${WORK:?work folder}"
PROCS="${PROCS:-3}"
PY="${PY:-.venv/bin/python}"
export PYTHONPATH=.
mkdir -p "$WORK/logs"
run() { echo "== $* ($(date -u +%H:%M:%S) UTC)"; "$PY" -u scripts/fm_lw.py "$@" 2>&1 | grep -v 'Warning' | tee -a "$WORK/logs/fm_lw.log"; }

run worlds --data "$DATA" --cache "$WORK/cache" --procs "$PROCS"
run fit    --cache "$WORK/cache" --out "$WORK/out"
run report --cache "$WORK/cache" --out "$WORK/out"
run score  --data "$DATA" --out "$WORK/out"
for s in 12346 12347 12348 12349; do run score --data "$DATA" --out "$WORK/out" --seed "$s"; done
echo "== done; pack: tar czf fm_lw_results.tgz -C $WORK out logs (cache not needed)"
