#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
ARM=${R1_ARM:-r1_xdec_s82:xdec:82:320}
IFS=: read -r TAG ARCH SEED DIM <<< "$ARM"
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/r1work}
RUN=${R1_RUN:-$DRIVE_DIR/run_$TAG}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

source "$KIT/recipes_0400/common/colab_bootstrap.sh"
setup_colab_venv "$LOCAL/venv"
setup_colab_data_and_store "$DRIVE_DIR" "$LOCAL" "$KIT" 1 1

say "Running Recipe 1 unit & causality tests before training..."
"$PY" -m pytest -q "$KIT/recipes_0400/common/tests" "$KIT/recipes_0400/r1_unified_fusion/tests" 2>&1 | tee -a "$LOG"

say "Starting Recipe 1 training ($TAG arch=$ARCH d=$DIM seed=$SEED)..."
"$PY" -m recipes_0400.r1_unified_fusion.train_r1 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
  --out-dir "$RUN/out" --tag "$TAG" --arch "$ARCH" --seed "$SEED" --d "$DIM" \
  --epochs "${R1_EPOCHS:-4}" --batch-feeds "${R1_BATCH:-64}" --lr "${R1_LR:-4.5e-4}" \
  --pop-drop 0.60 --x2-drop 0.35 --cf-drop 0.25 --h-emb-drop 0.15 \
  --ssl-w 0.5 --ssl-vt 8 --aux-w 5.0 --aux-cat-w 5.0 --within-cat-w 0.5 --ndcg-w 0.3 \
  --oof-fold "${R1_OOF_FOLD:--1}" --device cuda 2>&1 | tee -a "$LOG"

say "RECIPE 1 DONE ($TAG) -> $RUN/out"
