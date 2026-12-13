#!/usr/bin/env bash
set -euo pipefail

WORK=${WORK_ROOT:-.}/v2_work
DATA=${AVITO_RAW:-data/competition}
KIT="$WORK/kits/v2_kit"
PY="$WORK/venv/bin/python"
OUT_ROOT=${TMP_ROOT:-tmp}/avito_v2/out/generative_l4
GDRIVE="gdrive:avito_s10_v2/run_generative_l4"
LOG="$WORK/logs/l4_generative.log"

mkdir -p "$OUT_ROOT/tiger" "$OUT_ROOT/cfm" "$WORK/logs"
export PYTHONPATH="$KIT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$WORK/bin:$PATH"
export RCLONE_CONFIG="$WORK/rclone.conf"
say() { printf "[%s] %s\n" "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

say "=== [GEN-L4] START: G1 (RQ-4 TIGER Hierarchical PMI) -> G2 (CFM DreamRec CFG-LLR + ODE) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"

if [ ! -s "$OUT_ROOT/tiger/tiger_rq4_feats_test.parquet" ]; then
  say ">>> Step 1/2: G1 RQ-4 TIGER Autoregressive Likelihood + Hierarchical PMI"
  "$PY" -m recipes_0400.v4_0410.generative_l4.rq4_tiger \
    --data "$DATA" --out-dir "$OUT_ROOT/tiger" \
    --d-model 256 --n-layers 4 --n-heads 4 \
    --train-files-n 192 --epochs 2 --batch-size 256 --lr 1.2e-3 --seed 42 --device cuda 2>&1 | tee -a "$LOG"
  rclone copy "$OUT_ROOT/tiger" "$GDRIVE/tiger" --exclude "*.npy" --transfers 4 2>&1 | tee -a "$LOG" || true
  say "<<< DONE G1 TIGER"
fi

if [ ! -s "$OUT_ROOT/cfm/cfm_dreamrec_feats_test.parquet" ]; then
  say ">>> Step 2/2: G2 Conditional Flow Matching (CFG-LLR Bayes Factor + Multi-Modal ODE)"
  "$PY" -m recipes_0400.v4_0410.generative_l4.cfm_dreamrec \
    --data "$DATA" --out-dir "$OUT_ROOT/cfm" \
    --d-model 256 --n-layers 3 \
    --train-files-n 160 --epochs 2 --batch-size 256 --lr 1.0e-3 --seed 42 --device cuda 2>&1 | tee -a "$LOG"
  rclone copy "$OUT_ROOT/cfm" "$GDRIVE/cfm" --transfers 4 2>&1 | tee -a "$LOG" || true
  say "<<< DONE G2 CFM"
fi

say "=== [GEN-L4] ALL DONE! ==="
