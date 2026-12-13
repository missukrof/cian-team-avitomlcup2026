#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
ARM=${R3_ARM:-r3_debiased_s82:debiased:82}
IFS=: read -r TAG MODE SEED <<< "$ARM"
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/r3work}
RUN=${R3_RUN:-$DRIVE_DIR/run_$TAG}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

source "$KIT/recipes_0400/common/colab_bootstrap.sh"
setup_colab_venv "$LOCAL/venv" scipy
setup_colab_data_and_store "$DRIVE_DIR" "$LOCAL" "$KIT" 1 1

"$PY" -m pytest -q "$KIT/recipes_0400/r3_debiased_top3/tests" 2>&1 | tee -a "$LOG"

if [ -s "$RUN/out/result_${TAG}.json" ]; then
  if "$PY" -c "import json; d=json.load(open('$RUN/out/result_${TAG}.json')); exit(0 if float(d.get('val_k4_pub', 1.0)) < 0.35 else 1)" 2>/dev/null; then
    say "Detected corrupted/NaN prior run in $RUN/out (val_k4_pub < 0.35); wiping for clean bfloat16 restart..."
    rm -f "$RUN/out/"*
  fi
fi

say "Training Recipe 3 ($TAG mode=$MODE seed=$SEED)..."
"$PY" -m recipes_0400.r3_debiased_top3.train_r3 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
  --out-dir "$RUN/out" --tag "$TAG" --mode "$MODE" --seed "$SEED" \
  --d "${R3_DIM:-320}" --epochs "${R3_EPOCHS:-4}" --oof-fold "${R3_OOF_FOLD:--1}" --device cuda 2>&1 | tee -a "$LOG"
say "RECIPE 3 DONE ($TAG) -> $RUN/out"
