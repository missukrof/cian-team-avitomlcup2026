#!/usr/bin/env bash
set -euo pipefail

WORK=${WORK_ROOT:-.}/v2_work
SCRATCH=${TMP_ROOT:-tmp}/avito_v2
DATA=${AVITO_RAW:-data/competition}
STORE="$SCRATCH/store"
KIT="$WORK/kits/v2_kit"
PY="$WORK/venv/bin/python"
RCLONE_BIN="$WORK/bin/rclone"
RCLONE_CFG="$WORK/rclone.conf"
GDRIVE_REMOTE="gdrive:avito_s10_v2"
LOG="$WORK/logs/h100_v2.log"
OUT_BASE="$WORK/out"

mkdir -p "$WORK/logs" "$OUT_BASE" "$STORE"
export PYTHONPATH="$KIT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
rc() { "$RCLONE_BIN" --config "$RCLONE_CFG" "$@"; }

say "=== STEP 0: H100 Environment Check ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tee -a "$LOG"
free -h | head -n 2 | tee -a "$LOG"
df -h hub/ /tmp | tee -a "$LOG"

say "=== STEP 1: Prepare dom tables & verify v2_0406 pytest ==="
"$PY" -m recipes_0400.common.prepare_dom --store "$STORE" --dom-table "$KIT/train_dom.parquet" 2>&1 | tee -a "$LOG"
"$PY" -m pytest -q "$KIT/recipes_0400/v2_0406/tests/test_v2_0406.py" 2>&1 | tee -a "$LOG"

say "=== STEP 2: Sync Module A draw e0 + val/test (saves 14 GB in /tmp) ==="
has_all_moda() {
  [ -s "$STORE/modA_v2_meta.json" ] && \
  [ -s "$STORE/val/modA_v2.npy" ] && \
  [ -s "$STORE/test/modA_v2.npy" ] && \
  [ "$(find "$STORE" -maxdepth 2 -name 'modA_v2_e0.npy' -size +100M | wc -l)" -ge 16 ]
}

if ! has_all_moda; then
  rc copy "$GDRIVE_REMOTE/store_modA_v2" "$STORE" --exclude "*_e1.npy" --transfers 8 --fast-list 2>&1 | tee -a "$LOG"
fi

has_all_moda || { say "ERROR: Module A e0 verification failed!"; exit 1; }
say "Module A e0 READY locally in $STORE ($(df -h /tmp | awk 'NR==2{print $4}') free in /tmp)"

run_arm() {
  local TAG=$1 ARCH=$2 SEED=$3 DIM=$4 EP=$5 LR=$6
  local EXTRA_ARGS=${7:-""}
  local RUN_OUT="$OUT_BASE/run_$TAG/out"
  if [ -s "$RUN_OUT/result_${TAG}.json" ]; then
    say ">>> $TAG already finished, skipping."
    return 0
  fi
  mkdir -p "$RUN_OUT"
  say ">>> Starting $TAG (arch=$ARCH d=$DIM seed=$SEED epochs=$EP lr=$LR draws=1 extra='$EXTRA_ARGS')..."
  "$PY" -m recipes_0400.v2_0406.train_v2 \
    --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
    --out-dir "$RUN_OUT" --tag "$TAG" --arch "$ARCH" --d "$DIM" --seed "$SEED" \
    --epochs "$EP" --batch-feeds 64 --lr "$LR" --draws 1 --val-every 10000 --device cuda $EXTRA_ARGS 2>&1 | tee -a "$LOG"

  rm -f "$RUN_OUT/ckpt_last.pt" "$RUN_OUT/ckpt_${TAG}.pt"
  say "Uploading $TAG/out to $GDRIVE_REMOTE/run_$TAG/out ..."
  rc copy "$RUN_OUT" "$GDRIVE_REMOTE/run_$TAG/out" --exclude "ckpt_*.pt" --transfers 8 2>&1 | tee -a "$LOG"
  say "<<< DONE $TAG (disk free on hub/: $(df -h hub/ | awk 'NR==2{print $4}'))"
}

run_arm hstu_rf_s82  hstu_rf  82 384 4 4.0e-4
run_arm xdec_v2_s83  xdec_v2  83 384 4 4.0e-4 "--berkson-inj-prob 0.40 --berkson-inj-k 24 --future-x2-vt-w 0.30"
run_arm joint_v2_s82_berk joint_v2 82 384 4 4.0e-4 "--berkson-inj-prob 0.40 --berkson-inj-k 24 --future-x2-vt-w 0.30"

say ">>> skip gbdt_300k_s82: this arm runs on Colab, not on H100"

say "=== H100 v2_0406 STAGE-1 PIPELINE COMPLETE ==="
