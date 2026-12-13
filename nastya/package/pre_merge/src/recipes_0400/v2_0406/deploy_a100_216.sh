#!/usr/bin/env bash
set -euo pipefail

WORK=runs/avito
GDRIVE="gdrive:avito_s10_v2"
DATA="$WORK/competition"
STORE="$WORK/store"
KITS="$WORK/kits"
KIT="$KITS/v2_kit"
VENV="$WORK/venv"
PY="$VENV/bin/python"
LOG="$WORK/a100_216.log"

mkdir -p "$WORK" "$DATA" "$STORE" "$KITS"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

say "=== STEP 0: Hardware, Swap (48G), and Venv ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tee -a "$LOG"
free -h | tee -a "$LOG"
if [ ! -f /swapfile_avito ]; then
  say "Creating 48G NVMe swap safety net..."
  sudo fallocate -l 48G /swapfile_avito
  sudo chmod 600 /swapfile_avito
  sudo mkswap /swapfile_avito >/dev/null
  sudo swapon /swapfile_avito
fi
swapon --show | tee -a "$LOG"

if [ ! -x "$PY" ]; then
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"
  uv venv -q --python 3.12 "$VENV"
  uv pip install -q --python "$PY" torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  uv pip install -q --python "$PY" numpy==1.26.4 polars==1.14.0 scipy lightgbm catboost scikit-learn pytest
fi

say "=== STEP 1: Unpack v2_kit_code & fetch train_dom, competition, s10_store, modA_v2 ==="
tar -xzf "$KITS/v2_kit_code.tar.gz" -C "$KITS"
if [ ! -s "$KIT/train_dom.parquet" ]; then
  rclone copy "$GDRIVE/recipes_0400/kits" ${TMP_ROOT:-tmp}/v2_dom --include "v2_kit.tar.gz" --transfers 4 2>&1 | tee -a "$LOG"
  tar -xzf ${TMP_ROOT:-tmp}/v2_dom/v2_kit.tar.gz -C ${TMP_ROOT:-tmp}/v2_dom v2_kit/train_dom.parquet
  mv ${TMP_ROOT:-tmp}/v2_dom/v2_kit/train_dom.parquet "$KIT/train_dom.parquet"
  rm -rf ${TMP_ROOT:-tmp}/v2_dom
fi

for s in train val test; do
  if [ ! -s "$DATA/$s/item_embeddings/data.memmap" ]; then
    say "Downloading $s/item_embeddings..."
    rclone copy "$GDRIVE/competition/$s/item_embeddings" "$DATA/$s/item_embeddings" \
      --transfers 8 --drive-chunk-size 128M --fast-list --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
  fi
done

if [ ! -f "$STORE/test/hitem.npy" ]; then
  for s in train val test; do
    if [ ! -f "$DATA/$s/.impressions_done" ]; then
      say "Downloading $s/impressions..."
      rclone copy "$GDRIVE/competition/$s/impressions" "$DATA/$s/impressions" \
        --transfers 16 --checkers 32 --fast-list --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
      touch "$DATA/$s/.impressions_done"
    fi
  done
fi

if [ ! -f "$STORE/.agepop_done" ]; then
  if [ ! -s "$WORK/s10_store.tar" ]; then
    say "Downloading s10_store.tar (23.2 GB)..."
    rclone copyto "$GDRIVE/s10_store.tar" "$WORK/s10_store.tar" \
      --drive-chunk-size 128M --multi-thread-streams 4 --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
  fi
  say "Extracting s10_store.tar..."
  tar -xf "$WORK/s10_store.tar" -C "$WORK"
  rm -f "$WORK/s10_store.tar"
fi

export PYTHONPATH="$KIT"
say "=== STEP 2: Prepare dom, hitem.npy, sync Module A, run pytest ==="
"$PY" -m recipes_0400.common.prepare_dom --store "$STORE" --dom-table "$KIT/train_dom.parquet" 2>&1 | tee -a "$LOG"
if [ ! -f "$STORE/test/hitem.npy" ]; then
  "$PY" "$KIT/ln/build_hitem.py" --store "$STORE" --data "$DATA" \
    --tags "train_0_32,train_32_64,train_64_96,train_96_128,train_128_160,train_160_192,train_192_224,train_224_256,train_256_288,train_288_320,train_320_352,train_352_384,train_384_416,train_416_448,train_448_480,train_480_512,val,test" \
    2>&1 | tee -a "$LOG"
fi
if [ ! -s "$STORE/modA_v2_meta.json" ] || [ "$(find "$STORE" -maxdepth 2 -name 'modA_v2_e*.npy' -size +100M | wc -l)" -lt 32 ]; then
  say "Downloading store_modA_v2 (~28.5 GB) from Drive..."
  rclone copy "$GDRIVE/store_modA_v2" "$STORE" --transfers 8 --fast-list 2>&1 | tee -a "$LOG"
fi
"$PY" -m pytest -q "$KIT/recipes_0400/v2_0406/tests/test_v2_0406.py" 2>&1 | tee -a "$LOG"

run_arm() {
  local TAG=$1 ARCH=$2 SEED=$3 DIM=$4 EP=$5 LR=$6
  local EXTRA=${7:-""}
  local RUN_OUT="$WORK/run_$TAG/out"
  local GDIR="$GDRIVE/run_$TAG/out"
  mkdir -p "$RUN_OUT"
  rclone copy "$GDIR" "$RUN_OUT" --transfers 4 2>&1 | tee -a "$LOG" || true
  if [ -s "$RUN_OUT/result_${TAG}.json" ]; then
    say ">>> $TAG already finished on Drive, skipping."
    return 0
  fi
  say ">>> Starting $TAG (arch=$ARCH d=$DIM seed=$SEED epochs=$EP lr=$LR extra='$EXTRA')..."
  "$PY" -m recipes_0400.v2_0406.train_v2 \
    --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
    --out-dir "$RUN_OUT" --tag "$TAG" --arch "$ARCH" --d "$DIM" --seed "$SEED" \
    --epochs "$EP" --batch-feeds 64 --lr "$LR" --val-every 10000 \
    --gdrive-dir "$GDIR" --device cuda $EXTRA 2>&1 | tee -a "$LOG"
  rclone copy "$RUN_OUT" "$GDIR" --transfers 8 2>&1 | tee -a "$LOG"
  say "<<< DONE $TAG (synced to $GDIR)"
}

run_arm xdec_v2_s82  xdec_v2  82 384 4 4.0e-4
run_arm joint_v2_s83 joint_v2 83 384 4 4.0e-4 "--berkson-inj-prob 0.40 --berkson-inj-k 24 --future-x2-vt-w 0.30"
say ">>> skip hstu_rf_s84: this arm runs on H100, not on A100"

if [ ! -s "$WORK/run_gbdt_300k_s83/out/result_gbdt_300k_s83.json" ]; then
  mkdir -p "$WORK/run_gbdt_300k_s83/out"
  say ">>> Starting gbdt_300k_s83..."
  "$PY" -m recipes_0400.v2_0406.train_gbdt_300k --store "$STORE" --out-dir "$WORK/run_gbdt_300k_s83/out" --tag gbdt_300k_s83 --seed 83 2>&1 | tee -a "$LOG"
  rclone copy "$WORK/run_gbdt_300k_s83/out" "$GDRIVE/run_gbdt_300k_s83/out" --transfers 8 2>&1 | tee -a "$LOG"
fi

say "=== A100 <server-ip> PIPELINE COMPLETE ==="
