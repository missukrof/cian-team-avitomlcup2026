#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export POLARS_MAX_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="runs/prism_phase1/src:runs/prism_phase0/src:runs/prism_phase0/pylib"

PY="runs/avito_v5/venv/bin/python"
SRC="runs/prism_phase1/src"
OUT="runs/prism_phase1/out"
LOGS="runs/prism_phase1/logs"
mkdir -p "$OUT" "$LOGS"

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

echo "[$(ts)] === PRISM Phase 1 Master Pipeline (4h-Lease Safe Mode, Incremental GDrive Sync) ==="

echo "[$(ts)] >>> Stage 1: Ensure BehaviorBridge 24D fp16 cache on all 16 train shards"
nice -n 19 ionice -c3 "$PY" -u "$SRC/precompute_m4_train.py" 2>&1 | tee -a "$LOGS/precompute_m4.log"

rclone --config runs/avito_v5/rclone.conf copy "$SRC" gdrive:avito_s10_v2/prism_phase1/code --transfers 4 --checkers 4 || true

if [ ! -f "$OUT/pairedge_v6/test.npy" ]; then
    echo "[$(ts)] >>> Stage 2: Training PairEdge-V6-Union (100% train, 1 full epoch, bs=96)"
    nice -n 19 ionice -c3 "$PY" -u "$SRC/train_pairedge_v6.py" \
        --d 384 --heads 8 --le 2 --ld 4 --epochs 1 --bs 96 --lr 5e-4 --seed 101 \
        --out-dir "$OUT/pairedge_v6" 2>&1 | tee -a "$LOGS/pairedge_v6.log"
else
    echo "[$(ts)] >>> Stage 2: PairEdge-V6-Union already complete (test.npy exists), skipping."
fi

if [ ! -f "$OUT/paretoconv/test.npy" ]; then
    echo "[$(ts)] >>> Stage 3: Training ParetoConv-Union (100% train, 1 full epoch, bs=96)"
    nice -n 19 ionice -c3 "$PY" -u "$SRC/train_paretoconv.py" \
        --d 384 --heads 8 --epochs 1 --bs 96 --lr 5e-4 --seed 202 \
        --out-dir "$OUT/paretoconv" 2>&1 | tee -a "$LOGS/paretoconv.log"
else
    echo "[$(ts)] >>> Stage 3: ParetoConv-Union already complete (test.npy exists), skipping."
fi

if [ ! -f "$OUT/avibe_top24/test.npy" ]; then
    echo "[$(ts)] >>> Stage 4: Training Grounded Hybrid configured model (8B) Top-24 Residual Reranker"
    nice -n 19 ionice -c3 "$PY" -u "$SRC/train_avibe_top24.py" \
        --pe-dir "$OUT/pairedge_v6" --pc-dir "$OUT/paretoconv" --out-dir "$OUT/avibe_top24" \
        --max-train-feeds 60000 --bs 16 --lr 1.5e-4 --epochs 1 --lora-r 16 --seed 303 \
        2>&1 | tee -a "$LOGS/avibe_top24.log"
else
    echo "[$(ts)] >>> Stage 4: Grounded Avibe Top-24 already complete (test.npy exists), skipping."
fi

echo "[$(ts)] >>> Stage 5: Running Unified Phase 1 Stack Audit & GDrive Upload"
nice -n 19 ionice -c3 "$PY" -u "$SRC/eval_phase1_stack.py" 2>&1 | tee -a "$LOGS/eval_stack.log"

echo "[$(ts)] === PRISM Phase 1 Master Pipeline ALL DONE! ==="
