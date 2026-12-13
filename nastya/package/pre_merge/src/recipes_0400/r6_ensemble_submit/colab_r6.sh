#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/r6work}
RUN=${R6_RUN:-$DRIVE_DIR/run_r6_final}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

PY=${R6_PY:-$LOCAL/venv/bin/python}
if [ ! -x "$PY" ]; then
  command -v uv >/dev/null || pip -q install uv
  uv venv -q --python 3.12 "$LOCAL/venv"
  uv pip install -q --python "$PY" numpy==1.26.4 polars==1.14.0 scipy catboost pytest
fi

STORE=$LOCAL/store
[ -f "$STORE/.agepop_done" ] || tar -xf "$DRIVE_DIR/s10_store.tar" -C "$LOCAL"
SAMPLE=$DRIVE_DIR/competition/sample_submission.parquet

export PYTHONPATH=$KIT PYTHONUNBUFFERED=1
"$PY" -m pytest -q "$KIT/recipes_0400/r6_ensemble_submit/tests" 2>&1 | tee -a "$LOG"

MANIFEST=${R6_MANIFEST:-}
if [ -z "$MANIFEST" ] || [ ! -s "$MANIFEST" ]; then
  say "Auto-discovering all finished Recipe 1-5 outputs + anchor_base96 in $DRIVE_DIR..."
  "$PY" -m recipes_0400.common.auto_manifest --drive-dir "$DRIVE_DIR" --out-dir "$RUN/manifests" 2>&1 | tee -a "$LOG"
  MANIFEST="$RUN/manifests/final_manifest.json"
fi

EXTRA=()
[ "${R6_ANON_LEAK:-1}" = "1" ] && EXTRA+=(--enable-anon-leak)
[ "${R6_VAL_OOF_CAL:-1}" = "1" ] && EXTRA+=(--enable-val-oof-cal)

say "Building Final #1 (Balanced Leader) and Final #2 (Private-Shield)..."
"$PY" -m recipes_0400.r6_ensemble_submit.build_finals \
  --store "$STORE" --manifest "$MANIFEST" --sample-submission "$SAMPLE" \
  --out-dir "$RUN/submissions" "${EXTRA[@]}" 2>&1 | tee -a "$LOG"
say "RECIPE 6 DONE -> $RUN/submissions (final1_balanced_leader.parquet & final2_private_shield.parquet)"
