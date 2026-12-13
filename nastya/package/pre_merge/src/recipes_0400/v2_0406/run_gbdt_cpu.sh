#!/usr/bin/env bash
set -euo pipefail
W=${WORK_ROOT:-.}/v2_work
T=${TMP_ROOT:-tmp}/avito_v2
export PYTHONPATH="$W/kits/v2_kit"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
LOG="$W/logs/gbdt_300k_s82.log"
OUT="$W/out/run_gbdt_300k_s82/out"
mkdir -p "$OUT"
echo "[$(date -u +%FT%TZ)] Starting Graph-SVD + gbdt_300k_s82 (nice -n 10)..." | tee -a "$LOG"
nice -n 10 "$W/venv/bin/python" -m recipes_0400.v2_0406.train_gbdt_300k \
  --store "$T/store" --out-dir "$OUT" --tag gbdt_300k_s82 --seed 82 2>&1 | tee -a "$LOG"
"$W/bin/rclone" --config "$W/rclone.conf" copy "$OUT" gdrive:avito_s10_v2/run_gbdt_300k_s82/out --transfers 8 2>&1 | tee -a "$LOG"
echo "[$(date -u +%FT%TZ)] DONE gbdt_300k_s82" | tee -a "$LOG"
