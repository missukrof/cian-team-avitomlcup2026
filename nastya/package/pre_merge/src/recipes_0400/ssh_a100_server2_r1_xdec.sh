#!/usr/bin/env bash
set -euo pipefail

BASE=/ephemeral/avito
KIT="$BASE/kits/r1_kit"
PY="$BASE/venv/bin/python"
DATA="$BASE/competition"
STORE="$BASE/store"
RUN="$BASE/run_r1_xdec_s82"
LOG="$BASE/server2_r1_xdec.log"

mkdir -p "$RUN/out"
export PYTHONPATH="$KIT"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

say "=== STARTING PARALLEL r1_xdec_s82 (arch=xdec, d=320, seed=82, epochs=2) ==="
"$PY" -m recipes_0400.r1_unified_fusion.train_r1 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
  --out-dir "$RUN/out" --tag r1_xdec_s82 --arch xdec --seed 82 --d 320 \
  --epochs 2 --batch-feeds 64 --lr 4.5e-4 \
  --pop-drop 0.60 --x2-drop 0.35 --cf-drop 0.25 --h-emb-drop 0.15 \
  --ssl-w 0.5 --ssl-vt 8 --aux-w 5.0 --aux-cat-w 5.0 --within-cat-w 0.5 --ndcg-w 0.3 \
  --val-every 10000 --oof-fold -1 --device cuda 2>&1 | tee -a "$LOG"

say "Uploading r1_xdec_s82/out to gdrive:avito_s10_v2/run_r1_xdec_s82/out ..."
rclone copy "$RUN/out" "gdrive:avito_s10_v2/run_r1_xdec_s82/out" --exclude "*.pt" 2>&1 | tee -a "$LOG"
say "=== r1_xdec_s82 COMPLETE AND UPLOADED ==="
