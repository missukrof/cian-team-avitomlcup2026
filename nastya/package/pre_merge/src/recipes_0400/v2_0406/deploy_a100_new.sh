#!/usr/bin/env bash
set -euo pipefail

WORK=${WORK:-/ephemeral/avito}
GDRIVE_REMOTE=${GDRIVE_REMOTE:-gdrive:avito_s10_v2}
DATA="$WORK/competition"
STORE="$WORK/store"
KITS="$WORK/kits"
KIT="$KITS/v2_kit"
VENV="$WORK/venv"
PY="$VENV/bin/python"
LOG="$WORK/a100_new_v2.log"

mkdir -p "$WORK" "$DATA" "$STORE" "$KITS"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

say "=== STEP 0: Hardware & Python Environment ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tee -a "$LOG"
free -h | tee -a "$LOG"
df -h "$WORK" | tee -a "$LOG"

if [ ! -x "$PY" ]; then
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || echo "8.0")
  major=${cc%%.*}
  if [ "${major:-8}" -ge 10 ]; then
    torch_pin="torch==2.7.1"; idx="https://download.pytorch.org/whl/cu128"
  else
    torch_pin="torch==2.6.0"; idx="https://download.pytorch.org/whl/cu124"
  fi
  say "Creating venv ($torch_pin from $idx, cc=$cc)..."
  uv venv -q --python 3.12 "$VENV"
  uv pip install -q --python "$PY" "$torch_pin" --index-url "$idx"
  uv pip install -q --python "$PY" numpy==1.26.4 polars==1.14.0 scipy lightgbm catboost scikit-learn pytest
fi

say "=== STEP 1: Sync v2_kit, competition, s10_store.tar from Drive ==="
if [ ! -d "$KIT/recipes_0400/v2_0406" ]; then
  rclone copy "$GDRIVE_REMOTE/recipes_0400/kits" "$KITS" --include "v2_kit.tar.gz" --transfers 4 2>&1 | tee -a "$LOG"
  tar -xzf "$KITS/v2_kit.tar.gz" -C "$KITS"
fi

for s in train val test; do
  if [ ! -s "$DATA/$s/item_embeddings/data.memmap" ]; then
    say "Downloading $s/item_embeddings..."
    rclone copy "$GDRIVE_REMOTE/competition/$s/item_embeddings" "$DATA/$s/item_embeddings" \
      --transfers 8 --drive-chunk-size 128M --fast-list --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
  fi
done

if [ ! -f "$STORE/test/hitem.npy" ]; then
  for s in train val test; do
    if [ ! -f "$DATA/$s/.impressions_done" ]; then
      say "Downloading $s/impressions..."
      rclone copy "$GDRIVE_REMOTE/competition/$s/impressions" "$DATA/$s/impressions" \
        --transfers 16 --checkers 32 --fast-list --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
      touch "$DATA/$s/.impressions_done"
    fi
  done
fi

if [ ! -f "$STORE/.agepop_done" ]; then
  if [ ! -s "$WORK/s10_store.tar" ]; then
    say "Downloading s10_store.tar (23.2 GB)..."
    rclone copyto "$GDRIVE_REMOTE/s10_store.tar" "$WORK/s10_store.tar" \
      --drive-chunk-size 128M --multi-thread-streams 4 --drive-acknowledge-abuse 2>&1 | tee -a "$LOG"
  fi
  say "Extracting s10_store.tar..."
  tar -xf "$WORK/s10_store.tar" -C "$WORK"
  rm -f "$WORK/s10_store.tar"
fi

export PYTHONPATH="$KIT"
say "=== STEP 2: Prepare dom, hitem.npy & run pytest ==="
"$PY" -m recipes_0400.common.prepare_dom --store "$STORE" --dom-table "$KIT/train_dom.parquet" 2>&1 | tee -a "$LOG"
if [ ! -f "$STORE/test/hitem.npy" ]; then
  "$PY" "$KIT/ln/build_hitem.py" --store "$STORE" --data "$DATA" \
    --tags "train_0_32,train_32_64,train_64_96,train_96_128,train_128_160,train_160_192,train_192_224,train_224_256,train_256_288,train_288_320,train_320_352,train_352_384,train_384_416,train_416_448,train_448_480,train_480_512,val,test" \
    2>&1 | tee -a "$LOG"
fi
"$PY" -m pytest -q "$KIT/recipes_0400/v2_0406/tests/test_v2_0406.py" 2>&1 | tee -a "$LOG"

say "=== STEP 3: Build Module A (30D forensic features) & upload to Drive ==="
"$PY" -m recipes_0400.v2_0406.module_a_features --store "$STORE" --draws 2 2>&1 | tee -a "$LOG"
rclone copy "$STORE" "$GDRIVE_REMOTE/store_modA_v2" --include "**/modA_v2*.npy" --include "modA_v2_meta.json" --transfers 8 2>&1 | tee -a "$LOG"

run_arm() {
  local TAG=$1 ARCH=$2 SEED=$3 DIM=$4 EP=$5 LR=$6
  local RUN="$WORK/run_$TAG"
  if [ -s "$RUN/out/result_${TAG}.json" ]; then
    say ">>> $TAG already finished, skipping."
    return 0
  fi
  mkdir -p "$RUN/out"
  say ">>> Starting $TAG (arch=$ARCH d=$DIM seed=$SEED epochs=$EP lr=$LR)..."
  "$PY" -m recipes_0400.v2_0406.train_v2 \
    --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
    --out-dir "$RUN/out" --tag "$TAG" --arch "$ARCH" --d "$DIM" --seed "$SEED" \
    --epochs "$EP" --batch-feeds 64 --lr "$LR" --val-every 10000 --device cuda 2>&1 | tee -a "$LOG"
  say "Uploading $TAG/out to $GDRIVE_REMOTE/run_$TAG/out ..."
  rclone copy "$RUN/out" "$GDRIVE_REMOTE/run_$TAG/out" --exclude "*.pt" --transfers 8 2>&1 | tee -a "$LOG"
  say "<<< DONE $TAG"
}

run_arm xdec_v2_s82 xdec_v2 82 384 4 4.0e-4
run_arm xdec_v2_s83 xdec_v2 83 384 4 3.5e-4

say "=== STEP 5: Sync all Stage-1 runs from Drive & run ARGUS-v2 ==="
for dname in run_r1_joint_s82 run_r1_xdec_s82 run_r2_cf_full_s82 run_r2_cf_primary_s91 run_r3_debiased_s82 run_hstu_rf_s82 run_hstu_rf_s83 run_joint_v2_s82; do
  rclone copy "$GDRIVE_REMOTE/$dname/out" "$WORK/$dname/out" --exclude "*.pt" --transfers 8 2>/dev/null || true
done
rclone copy "$GDRIVE_REMOTE/recipes_0400/anchor_base96" "$WORK/recipes_0400/anchor_base96" --transfers 4 2>/dev/null || true

RUN4="$WORK/run_r4_argus_v2_s42"
mkdir -p "$RUN4/out" "$RUN4/manifests"
"$PY" -m recipes_0400.common.auto_manifest --drive-dir "$WORK" --out-dir "$RUN4/manifests" 2>&1 | tee -a "$LOG"
S1_ARG=()
if [ -s "$RUN4/manifests/stage1_manifest.json" ] && [ "$(cat "$RUN4/manifests/stage1_manifest.json")" != "{}" ]; then
  S1_ARG=(--stage1-json "$RUN4/manifests/stage1_manifest.json")
fi
"$PY" -m recipes_0400.r4_argus_stack.train_r4 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
  --out-dir "$RUN4/out" --tag r4_argus_v2_s42 "${S1_ARG[@]}" \
  --cb-iters 1500 --lgb-iters 1500 --tabm-epochs 4 --device cuda 2>&1 | tee -a "$LOG"
rclone copy "$RUN4/out" "$GDRIVE_REMOTE/run_r4_argus_v2_s42/out" --exclude "*.pt" --transfers 8 2>&1 | tee -a "$LOG"
say "=== NEW A100 FULL PIPELINE COMPLETE ==="
