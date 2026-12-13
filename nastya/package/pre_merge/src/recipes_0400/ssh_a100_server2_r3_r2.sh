#!/usr/bin/env bash
set -euo pipefail

WORK=${WORK:-/ephemeral/avito}
GDRIVE_REMOTE=${GDRIVE_REMOTE:-gdrive:avito_s10_v2}
GDRIVE_REMOTE_NAME=${GDRIVE_REMOTE%%:*}
SYNC_DRIVE=${SYNC_DRIVE:-1}
KEEP_TAR=${KEEP_TAR:-0}

R3_TAG=${R3_TAG:-r3_debiased_s82}
R3_MODE=${R3_MODE:-debiased}
R3_SEED=${R3_SEED:-82}
R3_DIM=${R3_DIM:-320}
R3_EPOCHS=${R3_EPOCHS:-2}
R3_BATCH=${R3_BATCH:-64}
R3_LR=${R3_LR:-3.5e-4}
R3_VAL_EVERY=${R3_VAL_EVERY:-5000}

R2_TAG=${R2_TAG:-r2_cf_full_s82}
R2_MODE=${R2_MODE:-cf_full}
R2_SEED=${R2_SEED:-82}
R2_DIM=${R2_DIM:-320}
R2_CFDIM=${R2_CFDIM:-32}
R2_EMBED_STEPS=${R2_EMBED_STEPS:-2000}
R2_EPOCHS=${R2_EPOCHS:-2}
R2_BATCH=${R2_BATCH:-64}
R2_LR=${R2_LR:-3.5e-4}
R2_VAL_EVERY=${R2_VAL_EVERY:-10000}

DATA="$WORK/competition"
STORE="$WORK/store"
KITS="$WORK/kits"
VENV="$WORK/venv"
PY="$VENV/bin/python"
LOG="$WORK/server2.log"

mkdir -p "$WORK" "$DATA" "$STORE" "$KITS"
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

rclone_push_dir() {
  local local_sub="$1" remote_sub="$2"
  [ "$SYNC_DRIVE" = "1" ] || return 0
  command -v rclone >/dev/null || return 0
  say "Syncing $local_sub -> $GDRIVE_REMOTE/$remote_sub ..."
  rclone copy "$local_sub" "$GDRIVE_REMOTE/$remote_sub" \
    --transfers 8 --checkers 16 2>&1 | tee -a "$LOG" || true
}

say "=== STEP 0: Hardware & Python environment ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tee -a "$LOG"
free -h | tee -a "$LOG"
df -h "$WORK" | tee -a "$LOG"

if [ ! -x "$PY" ]; then
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 || echo "8.0")
  major=${cc%%.*}
  if [ "${major:-8}" -ge 10 ]; then
    torch_pin="torch==2.7.1"; idx="https://download.pytorch.org/whl/cu128"
  else
    torch_pin="torch==2.6.0"; idx="https://download.pytorch.org/whl/cu124"
  fi
  say "Creating shared venv ($torch_pin from $idx, GPU cc=$cc)..."
  uv venv -q --python 3.12 "$VENV"
  uv pip install -q --python "$PY" "$torch_pin" --index-url "$idx"
  uv pip install -q --python "$PY" numpy==1.26.4 polars==1.14.0 scipy lightgbm catboost scikit-learn pytest
fi

say "=== STEP 1: Downloading data & kits from Google Drive ==="
if [ "$SYNC_DRIVE" = "1" ]; then
  if ! command -v rclone >/dev/null; then
    say "Installing rclone..."
    curl -fsSL https://rclone.org/install.sh | sudo bash 2>/dev/null || curl -fsSL https://rclone.org/install.sh | bash
  fi
  if ! rclone listremotes | grep -q "^${GDRIVE_REMOTE_NAME}:$"; then
    say "STOP: rclone remote '${GDRIVE_REMOTE_NAME}:' not configured!"
    exit 2
  fi

  say "Downloading r2/r3 kits..."
  rclone copy "$GDRIVE_REMOTE/recipes_0400/kits" "$KITS" \
    --include "r2_kit.tar" --include "r3_kit.tar" --transfers 8 --fast-list

  for s in train val test; do
    if [ ! -s "$DATA/$s/item_embeddings/data.memmap" ]; then
      say "Downloading $s/item_embeddings..."
      rclone copy "$GDRIVE_REMOTE/competition/$s/item_embeddings" "$DATA/$s/item_embeddings" \
        --transfers 8 --drive-chunk-size 128M --fast-list --drive-acknowledge-abuse
    fi
  done

  if [ ! -f "$STORE/test/hitem.npy" ]; then
    for s in train val test; do
      if [ ! -f "$DATA/$s/.impressions_done" ]; then
        say "Downloading $s/impressions (for hitem.npy)..."
        rclone copy "$GDRIVE_REMOTE/competition/$s/impressions" "$DATA/$s/impressions" \
          --transfers 16 --checkers 32 --fast-list --drive-acknowledge-abuse
        touch "$DATA/$s/.impressions_done"
      fi
    done
  fi

  if [ ! -f "$STORE/.agepop_done" ]; then
    if [ ! -s "$WORK/s10_store.tar" ]; then
      say "Downloading s10_store.tar (23.2 GB)..."
      rclone copyto "$GDRIVE_REMOTE/s10_store.tar" "$WORK/s10_store.tar" \
        --drive-chunk-size 128M --multi-thread-streams 4 --drive-acknowledge-abuse
    fi
    say "Extracting s10_store.tar into $WORK..."
    tar -xf "$WORK/s10_store.tar" -C "$WORK"
    [ "$KEEP_TAR" = "0" ] && rm -f "$WORK/s10_store.tar"
  fi
fi

say "=== STEP 2: Unpacking kits, dom_e11 & hitem.npy ==="
for k in r2 r3; do
  rm -rf "$KITS/${k}_kit"
  tar -xf "$KITS/${k}_kit.tar" -C "$KITS"
done

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

say "Preparing dom_e11.npy / order_w_e11.npy / hold_e11.npy..."
PYTHONPATH="$KITS/r3_kit" "$PY" -m recipes_0400.common.prepare_dom \
  --store "$STORE" --dom-table "$KITS/r3_kit/train_dom.parquet" 2>&1 | tee -a "$LOG"

if [ ! -f "$STORE/test/hitem.npy" ]; then
  say "Building hitem.npy across all 18 stores..."
  PYTHONPATH="$KITS/r3_kit" "$PY" "$KITS/r3_kit/ln/build_hitem.py" --store "$STORE" --data "$DATA" \
    --tags "train_0_32,train_32_64,train_64_96,train_96_128,train_128_160,train_160_192,train_192_224,train_224_256,train_256_288,train_288_320,train_320_352,train_352_384,train_384_416,train_416_448,train_448_480,train_480_512,val,test" \
    2>&1 | tee -a "$LOG"
fi

say "Running quick pytest verification for R3 / R2..."
PYTHONPATH="$KITS/r3_kit" "$PY" -m pytest -q "$KITS/r3_kit/recipes_0400/common/tests" "$KITS/r3_kit/recipes_0400/r3_debiased_top3/tests" 2>&1 | tee -a "$LOG"
PYTHONPATH="$KITS/r2_kit" "$PY" -m pytest -q "$KITS/r2_kit/recipes_0400/r2_deep_cf/tests" 2>&1 | tee -a "$LOG"

R3_OUT="$WORK/run_$R3_TAG/out"
if [ -s "$R3_OUT/result_${R3_TAG}.json" ]; then
  say "=== STEP 3: $R3_TAG already finished ($R3_OUT/result_${R3_TAG}.json), skipping ==="
else
  say "=== STEP 3: Training Recipe 3 ($R3_TAG mode=$R3_MODE d=$R3_DIM epochs=$R3_EPOCHS lr=$R3_LR) ==="
  mkdir -p "$R3_OUT"
  PYTHONPATH="$KITS/r3_kit" "$PY" -m recipes_0400.r3_debiased_top3.train_r3 \
    --data "$DATA" --store "$STORE" --dom-table "$KITS/r3_kit/train_dom.parquet" \
    --out-dir "$R3_OUT" --tag "$R3_TAG" --mode "$R3_MODE" --seed "$R3_SEED" \
    --d "$R3_DIM" --epochs "$R3_EPOCHS" --batch-feeds "$R3_BATCH" --lr "$R3_LR" \
    --val-every "$R3_VAL_EVERY" --early-stop-drops 3 --oof-fold -1 --device cuda 2>&1 | tee -a "$LOG"
  rclone_push_dir "$R3_OUT" "run_$R3_TAG/out"
fi

R2_OUT="$WORK/run_$R2_TAG/out"
if [ -s "$R2_OUT/result_${R2_TAG}.json" ]; then
  say "=== STEP 4: $R2_TAG already finished ($R2_OUT/result_${R2_TAG}.json), skipping ==="
else
  say "=== STEP 4: Training Recipe 2 ($R2_TAG mode=$R2_MODE d=$R2_DIM cf_dim=$R2_CFDIM epochs=$R2_EPOCHS lr=$R2_LR) ==="
  mkdir -p "$R2_OUT"
  PYTHONPATH="$KITS/r2_kit" "$PY" -m recipes_0400.r2_deep_cf.train_r2 \
    --data "$DATA" --store "$STORE" --out-dir "$R2_OUT" \
    --tag "$R2_TAG" --mode "$R2_MODE" --seed "$R2_SEED" --d "$R2_DIM" --cf-dim "$R2_CFDIM" \
    --cf-embed-steps "$R2_EMBED_STEPS" --epochs "$R2_EPOCHS" --batch-feeds "$R2_BATCH" --lr "$R2_LR" \
    --val-every "$R2_VAL_EVERY" --early-stop-drops 3 \
    --use-user-loo 1 --use-period-slice 1 --oof-fold -1 --device cuda 2>&1 | tee -a "$LOG"
  rclone_push_dir "$R2_OUT" "run_$R2_TAG/out"
fi

say "=========================================================================="
say "SERVER 2 ALL DONE!"
say "  R3 output : $R3_OUT"
say "  R2 output : $R2_OUT"
say "=========================================================================="
