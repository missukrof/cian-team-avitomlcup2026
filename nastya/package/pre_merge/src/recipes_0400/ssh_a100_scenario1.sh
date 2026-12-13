#!/usr/bin/env bash
set -euo pipefail

WORK=${WORK:-${WORK_ROOT:-work}/avito}
GDRIVE_REMOTE=${GDRIVE_REMOTE:-gdrive:avito_s10_v2}
GDRIVE_REMOTE_NAME=${GDRIVE_REMOTE%%:*}
GDRIVE_ACC2_FOLDER_ID=${GDRIVE_ACC2_FOLDER_ID:-}
SYNC_DRIVE=${SYNC_DRIVE:-1}
KEEP_TAR=${KEEP_TAR:-0}

R1_TAG=${R1_TAG:-r1_joint_s82}
R1_ARCH=${R1_ARCH:-joint}
R1_SEED=${R1_SEED:-82}
R1_DIM=${R1_DIM:-256}
R1_EPOCHS=${R1_EPOCHS:-2}
R1_BATCH=${R1_BATCH:-64}
R1_LR=${R1_LR:-3.5e-4}

R4_TAG=${R4_TAG:-r4_argus_s42}
R4_CB_ITERS=${R4_CB_ITERS:-1500}
R4_LGB_ITERS=${R4_LGB_ITERS:-1500}
R4_TABM_EPOCHS=${R4_TABM_EPOCHS:-4}

DATA="$WORK/competition"
STORE="$WORK/store"
KITS="$WORK/kits"
VENV="$WORK/venv"
PY="$VENV/bin/python"
LOG="$WORK/scenario1.log"

mkdir -p "$WORK" "$DATA" "$STORE" "$KITS" "$WORK/recipes_0400/anchor_base96"
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

rclone_pull_runs() {
  [ "$SYNC_DRIVE" = "1" ] || return 0
  command -v rclone >/dev/null || return 0
  say "Pulling finished Colab runs (run_r*/out/) from Account 1 ($GDRIVE_REMOTE)..."
  rclone copy "$GDRIVE_REMOTE" "$WORK" \
    --exclude "competition/**" --exclude "recipes_0400/**" \
    --include "run_r*/out/**" --transfers 8 --checkers 16 --fast-list \
    --drive-acknowledge-abuse 2>&1 | tee -a "$LOG" || true
  if [ -n "$GDRIVE_ACC2_FOLDER_ID" ]; then
    say "Pulling finished Colab runs (run_r*/out/) from Account 2 (shared folder $GDRIVE_ACC2_FOLDER_ID)..."
    rclone copy "${GDRIVE_REMOTE_NAME}:" "$WORK" \
      --drive-root-folder-id "$GDRIVE_ACC2_FOLDER_ID" \
      --exclude "competition/**" --exclude "recipes_0400/**" --exclude "run_sf_*/**" --exclude "teacher_cache_*/**" \
      --include "run_r*/out/**" --transfers 8 --checkers 16 --fast-list \
      --drive-acknowledge-abuse 2>&1 | tee -a "$LOG" || true
  fi
}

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
    say "STOP: rclone remote '${GDRIVE_REMOTE_NAME}:' not configured! Provide rclone.conf or run 'rclone config'."
    exit 2
  fi

  say "Downloading r1/r4/r6 kits & anchor_base96..."
  rclone copy "$GDRIVE_REMOTE/recipes_0400/kits" "$KITS" \
    --include "r1_kit.tar" --include "r4_kit.tar" --include "r6_kit.tar" --transfers 8 --fast-list
  rclone copy "$GDRIVE_REMOTE/recipes_0400/anchor_base96" "$WORK/recipes_0400/anchor_base96" \
    --transfers 8 --fast-list
  rclone copyto "$GDRIVE_REMOTE/competition/sample_submission.parquet" "$DATA/sample_submission.parquet" --drive-acknowledge-abuse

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
for k in r1 r4 r6; do
  rm -rf "$KITS/${k}_kit"
  tar -xf "$KITS/${k}_kit.tar" -C "$KITS"
done

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

say "Preparing dom_e11.npy / order_w_e11.npy / hold_e11.npy..."
PYTHONPATH="$KITS/r1_kit" "$PY" -m recipes_0400.common.prepare_dom \
  --store "$STORE" --dom-table "$KITS/r1_kit/train_dom.parquet" 2>&1 | tee -a "$LOG"

if [ ! -f "$STORE/test/hitem.npy" ]; then
  say "Building hitem.npy across all 18 stores..."
  PYTHONPATH="$KITS/r1_kit" "$PY" "$KITS/r1_kit/ln/build_hitem.py" --store "$STORE" --data "$DATA" \
    --tags "train_0_32,train_32_64,train_64_96,train_96_128,train_128_160,train_160_192,train_192_224,train_224_256,train_256_288,train_288_320,train_320_352,train_352_384,train_384_416,train_416_448,train_448_480,train_480_512,val,test" \
    2>&1 | tee -a "$LOG"
fi

say "Running quick pytest verification for R1 / R4 / R6..."
PYTHONPATH="$KITS/r1_kit" "$PY" -m pytest -q "$KITS/r1_kit/recipes_0400/common/tests" "$KITS/r1_kit/recipes_0400/r1_unified_fusion/tests" 2>&1 | tee -a "$LOG"
PYTHONPATH="$KITS/r4_kit" "$PY" -m pytest -q "$KITS/r4_kit/recipes_0400/r4_argus_stack/tests" 2>&1 | tee -a "$LOG"
PYTHONPATH="$KITS/r6_kit" "$PY" -m pytest -q "$KITS/r6_kit/recipes_0400/r6_ensemble_submit/tests" 2>&1 | tee -a "$LOG"

R1_OUT="$WORK/run_$R1_TAG/out"
if [ -s "$R1_OUT/result_${R1_TAG}.json" ]; then
  say "=== STEP 3: $R1_TAG already finished ($R1_OUT/result_${R1_TAG}.json), skipping ==="
else
  say "=== STEP 3: Training Recipe 1 ($R1_TAG arch=$R1_ARCH d=$R1_DIM epochs=$R1_EPOCHS batch=$R1_BATCH) ==="
  mkdir -p "$R1_OUT"
  PYTHONPATH="$KITS/r1_kit" "$PY" -m recipes_0400.r1_unified_fusion.train_r1 \
    --data "$DATA" --store "$STORE" --dom-table "$KITS/r1_kit/train_dom.parquet" \
    --out-dir "$R1_OUT" --tag "$R1_TAG" --arch "$R1_ARCH" --seed "$R1_SEED" --d "$R1_DIM" \
    --epochs "$R1_EPOCHS" --batch-feeds "$R1_BATCH" --lr "$R1_LR" \
    --pop-drop 0.60 --x2-drop 0.35 --cf-drop 0.25 --h-emb-drop 0.15 \
    --ssl-w 0.5 --ssl-vt 8 --aux-w 5.0 --aux-cat-w 5.0 --within-cat-w 0.5 --ndcg-w 0.3 \
    --val-every 5000 --early-stop-drops 3 --oof-fold -1 --device cuda 2>&1 | tee -a "$LOG"
  rclone_push_dir "$R1_OUT" "run_$R1_TAG/out"
fi

rclone_pull_runs
R4_RUN="$WORK/run_$R4_TAG"
R4_OUT="$R4_RUN/out"
if [ -s "$R4_OUT/result_${R4_TAG}.json" ]; then
  say "=== STEP 4: $R4_TAG already finished ($R4_OUT/result_${R4_TAG}.json), skipping ==="
else
  say "=== STEP 4: Training Recipe 4 ($R4_TAG: CatBoost QSM + LGBM rank_xendcg + TabM PLE) ==="
  mkdir -p "$R4_OUT" "$R4_RUN/manifests"
  PYTHONPATH="$KITS/r4_kit" "$PY" -m recipes_0400.common.auto_manifest \
    --drive-dir "$WORK" --out-dir "$R4_RUN/manifests" 2>&1 | tee -a "$LOG"
  STAGE1_ARG=()
  if [ -s "$R4_RUN/manifests/stage1_manifest.json" ] && [ "$(cat "$R4_RUN/manifests/stage1_manifest.json")" != "{}" ]; then
    STAGE1_ARG=(--stage1-json "$R4_RUN/manifests/stage1_manifest.json")
  fi
  PYTHONPATH="$KITS/r4_kit" "$PY" -m recipes_0400.r4_argus_stack.train_r4 \
    --data "$DATA" --store "$STORE" --dom-table "$KITS/r4_kit/train_dom.parquet" \
    --out-dir "$R4_OUT" --tag "$R4_TAG" "${STAGE1_ARG[@]}" \
    --cb-iters "$R4_CB_ITERS" --lgb-iters "$R4_LGB_ITERS" \
    --tabm-epochs "$R4_TABM_EPOCHS" --device cuda 2>&1 | tee -a "$LOG"
  rclone_push_dir "$R4_OUT" "run_$R4_TAG/out"
fi

rclone_pull_runs
R6_RUN="$WORK/run_r6_final"
mkdir -p "$R6_RUN/manifests" "$R6_RUN/submissions"
say "=== STEP 5: Recipe 6 — Assembling Final #1 (Balanced Leader) & Final #2 (Private-Shield) ==="
PYTHONPATH="$KITS/r6_kit" "$PY" -m recipes_0400.common.auto_manifest \
  --drive-dir "$WORK" --out-dir "$R6_RUN/manifests" 2>&1 | tee -a "$LOG"

PYTHONPATH="$KITS/r6_kit" "$PY" -m recipes_0400.r6_ensemble_submit.build_finals \
  --store "$STORE" --manifest "$R6_RUN/manifests/final_manifest.json" \
  --sample-submission "$DATA/sample_submission.parquet" \
  --out-dir "$R6_RUN/submissions" --enable-anon-leak --enable-val-oof-cal 2>&1 | tee -a "$LOG"

rclone_push_dir "$R6_RUN/submissions" "run_r6_final/submissions"
rclone_push_dir "$R6_RUN/manifests" "run_r6_final/manifests"

say "=========================================================================="
say "SCENARIO 1 ALL DONE!"
say "  R1 output : $R1_OUT"
say "  R4 output : $R4_OUT"
say "  Finals    : $R6_RUN/submissions/final1_balanced_leader.parquet"
say "              $R6_RUN/submissions/final2_private_shield.parquet"
say "=========================================================================="
