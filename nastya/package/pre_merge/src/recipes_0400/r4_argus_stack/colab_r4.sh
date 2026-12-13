#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
TAG=${R4_TAG:-r4_argus_s42}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/r4work}
RUN=${R4_RUN:-$DRIVE_DIR/run_$TAG}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

source "$KIT/recipes_0400/common/colab_bootstrap.sh"
setup_colab_venv "$LOCAL/venv" lightgbm catboost scikit-learn
setup_colab_data_and_store "$DRIVE_DIR" "$LOCAL" "$KIT" 1 1

"$PY" -m pytest -q "$KIT/recipes_0400/r4_argus_stack/tests" 2>&1 | tee -a "$LOG"

STAGE1_JSON=${R4_STAGE1_JSON:-}
if [ -z "$STAGE1_JSON" ]; then
  say "Auto-discovering finished Stage-1 OOF outputs in $DRIVE_DIR..."
  "$PY" -m recipes_0400.common.auto_manifest --drive-dir "$DRIVE_DIR" --out-dir "$RUN/manifests" 2>&1 | tee -a "$LOG"
  if [ -s "$RUN/manifests/stage1_manifest.json" ] && [ "$(cat "$RUN/manifests/stage1_manifest.json")" != "{}" ]; then
    STAGE1_JSON="$RUN/manifests/stage1_manifest.json"
  fi
fi
STAGE1_ARG=()
[ -n "$STAGE1_JSON" ] && STAGE1_ARG=(--stage1-json "$STAGE1_JSON")

say "Running Recipe 4 ARGUS-Stack ($TAG)..."
"$PY" -m recipes_0400.r4_argus_stack.train_r4 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
  --out-dir "$RUN/out" --tag "$TAG" "${STAGE1_ARG[@]}" \
  --cb-iters "${R4_CB_ITERS:-1500}" --lgb-iters "${R4_LGB_ITERS:-1500}" \
  --tabm-epochs "${R4_TABM_EPOCHS:-4}" --device cuda 2>&1 | tee -a "$LOG"
say "RECIPE 4 DONE ($TAG) -> $RUN/out"
