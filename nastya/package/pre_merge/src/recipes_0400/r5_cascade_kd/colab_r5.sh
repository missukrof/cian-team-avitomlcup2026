#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
TAG=${R5_TAG:-r5_cascade_kd_s82}
MODE=${R5_MODE:-both}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/r5work}
RUN=${R5_RUN:-$DRIVE_DIR/run_$TAG}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

source "$KIT/recipes_0400/common/colab_bootstrap.sh"
setup_colab_venv "$LOCAL/venv"
setup_colab_data_and_store "$DRIVE_DIR" "$LOCAL" "$KIT" 1 1

"$PY" -m pytest -q "$KIT/recipes_0400/r5_cascade_kd/tests" 2>&1 | tee -a "$LOG"

STAGE1_JSON=${R5_STAGE1_JSON:-}
if [ -z "$STAGE1_JSON" ]; then
  say "Auto-discovering finished Stage-1 OOF outputs in $DRIVE_DIR..."
  "$PY" -m recipes_0400.common.auto_manifest --drive-dir "$DRIVE_DIR" --out-dir "$RUN/manifests" 2>&1 | tee -a "$LOG"
  if [ -s "$RUN/manifests/stage1_manifest.json" ] && [ "$(cat "$RUN/manifests/stage1_manifest.json")" != "{}" ]; then
    STAGE1_JSON="$RUN/manifests/stage1_manifest.json"
  fi
fi
S1_ARG=()
[ -n "$STAGE1_JSON" ] && S1_ARG=(--stage1-json "$STAGE1_JSON")

say "Running Recipe 5 ($TAG mode=$MODE)..."
"$PY" -m recipes_0400.r5_cascade_kd.train_r5 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
  --out-dir "$RUN/out" --tag "$TAG" --mode "$MODE" "${S1_ARG[@]}" \
  --d-top40 "${R5_D_TOP40:-384}" --d-kd "${R5_D_KD:-320}" --kd-arch "${R5_KD_ARCH:-xdec}" \
  --epochs "${R5_EPOCHS:-4}" --device cuda 2>&1 | tee -a "$LOG"
say "RECIPE 5 DONE ($TAG) -> $RUN/out"
