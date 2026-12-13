#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")/../.." && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
TAG=${GBDT_TAG:-gbdt_300k_s82}
SEED=${GBDT_SEED:-82}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/v2work}
RUN=${GBDT_RUN:-$DRIVE_DIR/run_$TAG}
LOCAL_OUT="$LOCAL/out_$TAG"
mkdir -p "$LOCAL" "$LOCAL_OUT" "$RUN/out"
LOG="$LOCAL/driver_${TAG}.log"
DRIVE_LOG="$RUN/driver.log"
_log_off=0
if [ -f "$LOG" ]; then _log_off=$(wc -c < "$LOG"); fi
_flush_drive() {
  local sz
  sz=$(wc -c < "$LOG" 2>/dev/null || echo 0)
  if [ "$sz" -gt "${_log_off}" ]; then
    if timeout 20 tail -c +$((_log_off + 1)) "$LOG" >> "$DRIVE_LOG"; then
      _log_off=$sz
    fi
  fi
}
say() {
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"
  _flush_drive || true
}

export PYTHONPATH="$KIT"
export PYTHONUNBUFFERED=1

if [ -s "$RUN/out/result_${TAG}.json" ]; then
  say "$TAG already finished ($RUN/out/result_${TAG}.json). Skipping."
  exit 0
fi

source "$KIT/recipes_0400/common/colab_bootstrap.sh"
setup_colab_venv "$LOCAL/venv" scipy lightgbm scikit-learn
if ! "$PY" -c "import scipy, lightgbm, sklearn" 2>/dev/null; then
  command -v uv >/dev/null || pip -q install uv
  uv pip install -q --python "$PY" scipy lightgbm scikit-learn
fi
setup_colab_data_and_store "$DRIVE_DIR" "$LOCAL" "$KIT" 1 1

has_all_moda() {
  local d="$1"
  [ -f "$d/modA_v2_meta.json" ] && [ -s "$d/val/modA_v2.npy" ] && [ -s "$d/test/modA_v2.npy" ] && \
  [ "$(find "$d" -maxdepth 2 -name 'modA_v2_e*.npy' 2>/dev/null | wc -l)" -ge 32 ]
}

if ! has_all_moda "$STORE"; then
  if has_all_moda "$DRIVE_DIR/store_modA_v2"; then
    say "Copying prebuilt Module A from Drive into $STORE..."
    cp -a "$DRIVE_DIR/store_modA_v2/." "$STORE/"
  else
    say "STOP: store_modA_v2 on Drive is incomplete."
    exit 2
  fi
fi

NPROC=$(nproc)
export OMP_NUM_THREADS="$NPROC" MKL_NUM_THREADS="$NPROC"
say "Starting $TAG seed=$SEED cores=$NPROC store=$STORE local_out=$LOCAL_OUT"
set +e
"$PY" -m recipes_0400.v2_0406.train_gbdt_300k \
  --store "$STORE" --out-dir "$LOCAL_OUT" --tag "$TAG" --seed "$SEED" \
  >> "$LOG" 2>&1 &
py_pid=$!
while kill -0 "$py_pid" 2>/dev/null; do
  _flush_drive || true
  sleep 20
done
wait "$py_pid"
rc=$?
set -e
_flush_drive || true
if [ "$rc" -ne 0 ]; then
  say "STOP: train_gbdt_300k exited $rc"
  exit "$rc"
fi
say "Copying results to $RUN/out"
cp -a "$LOCAL_OUT/." "$RUN/out/"
say "GBDT DONE ($TAG) -> $RUN/out"
