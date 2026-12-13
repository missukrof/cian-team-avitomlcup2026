#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
ARM=${R2_ARM:-r2_cf_full_s82:cf_full:82:320:32}
IFS=: read -r TAG MODE SEED DIM CFDIM <<< "$ARM"
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/r2work}
RUN=${R2_RUN:-$DRIVE_DIR/run_$TAG}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

source "$KIT/recipes_0400/common/colab_bootstrap.sh"
setup_colab_venv "$LOCAL/venv"
setup_colab_data_and_store "$DRIVE_DIR" "$LOCAL" "$KIT" 1 1

say "Running Recipe 2 unit tests..."
"$PY" -m pytest -q "$KIT/recipes_0400/r2_deep_cf/tests" 2>&1 | tee -a "$LOG"

say "Training Recipe 2 ($TAG mode=$MODE d=$DIM cf_dim=$CFDIM)..."
"$PY" -m recipes_0400.r2_deep_cf.train_r2 \
  --data "$DATA" --store "$STORE" --out-dir "$RUN/out" \
  --tag "$TAG" --mode "$MODE" --seed "$SEED" --d "$DIM" --cf-dim "$CFDIM" \
  --cf-embed-steps "${R2_EMBED_STEPS:-2000}" --epochs "${R2_EPOCHS:-4}" \
  --use-user-loo 1 --use-period-slice 1 --oof-fold "${R2_OOF_FOLD:--1}" --device cuda 2>&1 | tee -a "$LOG"
say "RECIPE 2 DONE ($TAG) -> $RUN/out"
