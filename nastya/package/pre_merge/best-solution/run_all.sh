#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"
mkdir -p logs
echo "== stage 1: final6 stacker (~5 min CPU) =="
"$PY" -I pipeline/stage1_final6.py 2>&1 | tee logs/stage1_final6.log
echo "== stage 2: anonlink layer (~2 min) =="
"$PY" -I pipeline/stage2_anonlink.py 2>&1 | tee logs/stage2_anonlink.log
echo "== verify =="
"$PY" -I pipeline/verify.py --inputs 2>&1 | tee logs/verify.log
echo "Submission: $(pwd)/outputs/final6_anonlink.parquet"
