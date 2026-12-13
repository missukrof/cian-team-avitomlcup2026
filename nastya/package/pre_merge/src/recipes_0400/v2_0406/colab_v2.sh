#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")/../.." && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
ARM=${V2_ARM:-joint_v2_s82:joint_v2:82:384}
IFS=: read -r TAG ARCH SEED DIM <<< "$ARM"
EPOCHS=${V2_EPOCHS:-4}
LR=${V2_LR:-4.0e-4}
BATCH=${V2_BATCH:-64}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/v2work}
RUN=${V2_RUN:-$DRIVE_DIR/run_$TAG}
mkdir -p "$LOCAL" "$RUN/out"
LOG=$RUN/driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

export PYTHONPATH="$KIT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

source "$KIT/recipes_0400/common/colab_bootstrap.sh"
setup_colab_venv "$LOCAL/venv" scipy lightgbm scikit-learn
if ! "$PY" -c "import scipy, lightgbm, sklearn" 2>/dev/null; then
  command -v uv >/dev/null || pip -q install uv
  uv pip install -q --python "$PY" scipy lightgbm scikit-learn
fi
setup_colab_data_and_store "$DRIVE_DIR" "$LOCAL" "$KIT" 1 1

say "Running v2_0406 unit & invariant tests before training..."
"$PY" -m pytest -q "$KIT/recipes_0400/v2_0406/tests/test_v2_0406.py" 2>&1 | tee -a "$LOG"

has_all_moda() {
  local d="$1"
  [ -f "$d/modA_v2_meta.json" ] && [ -s "$d/val/modA_v2.npy" ] && [ -s "$d/test/modA_v2.npy" ] && \
  [ "$(find "$d" -maxdepth 2 -name 'modA_v2_e*.npy' 2>/dev/null | wc -l)" -ge 32 ]
}

if ! has_all_moda "$STORE"; then
  if has_all_moda "$DRIVE_DIR/store_modA_v2"; then
    say "Copying prebuilt Module A (30D forensic features) from Drive into $STORE..."
    cp -a "$DRIVE_DIR/store_modA_v2/." "$STORE/"
  else
    say "Module A not fully present on Drive yet -> building locally (2 draws)..."
    "$PY" -m recipes_0400.v2_0406.module_a_features --store "$STORE" --draws 2 2>&1 | tee -a "$LOG"
  fi
fi

if [ "$ARCH" = "apex_v4" ]; then
  "$PY" -m pytest -q "$KIT/recipes_0400/v4_0410/tests" 2>&1 | tee -a "$LOG"
  "$PY" -m recipes_0400.v4_0410.train_v4 \
    --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
    --out-dir "$RUN/out" --tag "$TAG" --seed "$SEED" --d "$DIM" \
    --epochs "${V2_EPOCHS:-5}" --batch-feeds "${V2_BATCH:-32}" --lr "${V2_LR:-2.5e-4}" \
    --berkson-inj-prob 0 --future-x2-vt-w 0 --device cuda ${V2_EXTRA_ARGS:-} 2>&1 | tee -a "$LOG"
  exit 0
fi

say "Starting v2_0406 training ($TAG arch=$ARCH d=$DIM seed=$SEED epochs=$EPOCHS lr=$LR oof_fold=${V2_OOF_FOLD:--1})..."
"$PY" -m recipes_0400.v2_0406.train_v2 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT/train_dom.parquet" \
  --out-dir "$RUN/out" --tag "$TAG" --arch "$ARCH" --seed "$SEED" --d "$DIM" \
  --epochs "$EPOCHS" --batch-feeds "$BATCH" --lr "$LR" --draws "${V2_DRAWS:-1}" \
  --pop-drop 0.60 --x2-drop 0.35 --cf-drop 0.25 --h-emb-drop 0.15 --moda-fut-drop 0.40 \
  --ssl-w 0.5 --ssl-vt 8 --aux-w 5.0 --aux-cat-w 5.0 --within-cat-w 0.60 --ndcg-w 0.35 \
  --val-every 10000 --oof-fold "${V2_OOF_FOLD:--1}" --device cuda ${V2_EXTRA_ARGS:-} 2>&1 | tee -a "$LOG"

say "V2_0406 DONE ($TAG) -> $RUN/out"
