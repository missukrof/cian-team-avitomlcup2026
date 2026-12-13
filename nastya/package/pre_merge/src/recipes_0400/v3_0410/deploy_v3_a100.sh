#!/usr/bin/env bash
set -euo pipefail

WORK=${WORK:-$HOME/avito_v3}
SWAP_FILE=${SWAP_FILE:-/swapfile_avito}
GDRIVE="gdrive:avito_s10_v2"
DATA="$WORK/competition"
STORE="$WORK/store"
KITS="$WORK/kits"
KIT="$KITS/v2_kit"
VENV="$WORK/venv"
PY="$VENV/bin/python"
LOG="$WORK/v3_a100.log"

mkdir -p "$WORK" "$DATA" "$STORE" "$KITS"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

say "=== STEP 0: Hardware, Swap (48G), and Venv ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tee -a "$LOG"
free -h | tee -a "$LOG"
if [ ! -f "$SWAP_FILE" ] && [ "$(free -g | awk '/Swap:/{print $2}')" -lt 32 ]; then
  say "Creating 48G NVMe swap safety net at $SWAP_FILE..."
  sudo fallocate -l 48G "$SWAP_FILE" && sudo chmod 600 "$SWAP_FILE" && sudo mkswap "$SWAP_FILE" >/dev/null && sudo swapon "$SWAP_FILE"
fi

if [ ! -x "$PY" ]; then
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  uv venv -q --python 3.12 "$VENV"
  uv pip install -q --python "$PY" torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  uv pip install -q --python "$PY" numpy==1.26.4 polars==1.14.0 scipy lightgbm catboost scikit-learn pytest
fi

say "=== STEP 1: Unpack code kit & sync competition / s10_store / modA_v2 ==="
tar -xzf "$KITS/v2_kit_code.tar.gz" -C "$KITS"
if [ ! -s "$KIT/train_dom.parquet" ]; then
  rclone copy "$GDRIVE/recipes_0400/kits" ${TMP_ROOT:-tmp}/v3_dom --include "v2_kit.tar.gz" --transfers 4 2>&1 | tee -a "$LOG"
  tar -xzf ${TMP_ROOT:-tmp}/v3_dom/v2_kit.tar.gz -C ${TMP_ROOT:-tmp}/v3_dom v2_kit/train_dom.parquet
  mv ${TMP_ROOT:-tmp}/v3_dom/v2_kit/train_dom.parquet "$KIT/train_dom.parquet"
  rm -rf ${TMP_ROOT:-tmp}/v3_dom
fi

for s in train val test; do
  if [ ! -s "$DATA/$s/item_embeddings/data.memmap" ]; then
    rclone copy "$GDRIVE/competition/$s/item_embeddings" "$DATA/$s/item_embeddings" --transfers 8 --drive-chunk-size 128M --fast-list --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
  fi
done
if [ ! -f "$STORE/test/hitem.npy" ]; then
  for s in train val test; do
    if [ ! -f "$DATA/$s/.impressions_done" ]; then
      rclone copy "$GDRIVE/competition/$s/impressions" "$DATA/$s/impressions" --transfers 16 --checkers 32 --fast-list --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
      touch "$DATA/$s/.impressions_done"
    fi
  done
fi
if [ ! -f "$STORE/.agepop_done" ]; then
  rclone copyto "$GDRIVE/s10_store.tar" "$WORK/s10_store.tar" --drive-chunk-size 128M --multi-thread-streams 4 --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
  tar -xf "$WORK/s10_store.tar" -C "$WORK" && rm -f "$WORK/s10_store.tar"
fi

export PYTHONPATH="$KIT"
"$PY" -m recipes_0400.common.prepare_dom --store "$STORE" --dom-table "$KIT/train_dom.parquet" 2>&1 | tee -a "$LOG"
if [ ! -f "$STORE/test/hitem.npy" ]; then
  "$PY" "$KIT/ln/build_hitem.py" --store "$STORE" --data "$DATA" \
    --tags "train_0_32,train_32_64,train_64_96,train_96_128,train_128_160,train_160_192,train_192_224,train_224_256,train_256_288,train_288_320,train_320_352,train_352_384,train_384_416,train_416_448,train_448_480,train_480_512,val,test" 2>&1 | tee -a "$LOG"
fi
if [ ! -s "$STORE/modA_v2_meta.json" ]; then
  rclone copy "$GDRIVE/store_modA_v2" "$STORE" --transfers 8 --fast-list 2>&1 | tee -a "$LOG"
fi

say "=== STEP 2: Verify v3_0410 Unit Tests ==="
"$PY" -m pytest -q "$KIT/recipes_0400/v3_0410/tests/test_v3_0410.py" 2>&1 | tee -a "$LOG"

say "=== STEP 3: Module 1 — Continuous-Time Hawkes f5(t) Click-Trace ==="
if [ ! -s "$WORK/run_f5_hawkes_v3/out/result_f5_hawkes_v3.json" ]; then
  "$PY" -m recipes_0400.v3_0410.f5_hawkes_trace --store "$STORE" --out-dir "$WORK/run_f5_hawkes_v3/out" --tag f5_hawkes_v3 --seed 82 2>&1 | tee -a "$LOG"
  rclone copy "$WORK/run_f5_hawkes_v3/out" "$GDRIVE/run_f5_hawkes_v3/out" --transfers 8 2>&1 | tee -a "$LOG"
fi

say "=== STEP 4: Module 2 — Strictly Causal 64D Bipartite SVD Graph Embeddings ==="
"$PY" -m recipes_0400.v3_0410.causal_bipartite_svd64 --store "$STORE" --dim 64 --seed 82 2>&1 | tee -a "$LOG"

say "=== STEP 5: Module 3 — EdgeDRRankFormer (Doubly-Robust IPS + Edge-Biased Attention) ==="
run_v3() {
  local TAG=$1 SEED=$2 OOF=${3:--1}
  local RUN_OUT="$WORK/run_$TAG/out"
  local GDIR="$GDRIVE/run_$TAG/out"
  mkdir -p "$RUN_OUT"
  rclone copy "$GDIR" "$RUN_OUT" --transfers 4 2>&1 | tee -a "$LOG" || true
  if [ -s "$RUN_OUT/result_${TAG}.json" ]; then
    say ">>> $TAG already finished, skipping."
    return 0
  fi
  say ">>> Starting $TAG (EdgeDRRankFormer d=384 seed=$SEED oof=$OOF lr=2.5e-4)..."
  "$PY" -m recipes_0400.v3_0410.train_v3 \
    --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
    --out-dir "$RUN_OUT" --tag "$TAG" --d 384 --seed "$SEED" \
    --epochs 4 --batch-feeds 48 --lr 2.5e-4 --val-every 10000 \
    --early-stop-patience 4 --collapse-drop 0.004 --oof-fold "$OOF" \
    --gdrive-dir "$GDIR" --device cuda 2>&1 | tee -a "$LOG"
  rclone copy "$RUN_OUT" "$GDIR" --transfers 8 2>&1 | tee -a "$LOG"
}

run_v3 edge_dr_v3_s82 82 -1
run_v3 edge_dr_v3_s83_oof0 83 0
run_v3 edge_dr_v3_s84_oof1 84 1

say "=== V3_0410 A100 PIPELINE COMPLETE ==="
