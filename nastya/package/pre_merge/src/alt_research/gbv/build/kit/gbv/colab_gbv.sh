#!/usr/bin/env bash
set -euo pipefail
KIT=${GBV_KIT:-${COLAB_ROOT:-.}/v2_kit}
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/v2work}
RUN=${GBV_RUN:-$DRIVE_DIR/run_gbv}
OUT=$LOCAL/out_gbv
STAGES=${GBV_STAGES:-"x83,lam,bin mlp sub,x84"}
mkdir -p "$LOCAL" "$OUT" "$RUN/out"
LOG=$LOCAL/driver_gbv.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
watch_once() { { date -u; tail -n 45 "$LOG"; free -g | sed -n 2p; df -h /content | tail -1; } > "$LOCAL/gbv_watch.tmp" 2>&1; if [ -f "$DRIVE_DIR/gbv_watch.txt" ]; then timeout 30 bash -c "cat \"$LOCAL/gbv_watch.tmp\" > \"$DRIVE_DIR/gbv_watch.txt\"" || true; fi; }
( while true; do watch_once; sleep 120; done ) > /dev/null 2>&1 &
WATCH_PID=$!
trap 'watch_once; kill $WATCH_PID 2> /dev/null || true' EXIT

export PYTHONPATH="$KIT" PYTHONUNBUFFERED=1
source "$KIT/recipes_0400/common/colab_bootstrap.sh"
setup_colab_venv "$LOCAL/venv" scipy lightgbm scikit-learn
"$PY" -c "import scipy, lightgbm, sklearn, torch, polars" 2> /dev/null || { command -v uv > /dev/null || pip -q install uv; uv pip install -q --python "$PY" scipy lightgbm scikit-learn; }
"$PY" -c "import scipy, lightgbm, sklearn, torch, polars; print('lightgbm', lightgbm.__version__, 'torch', torch.__version__)" | tee -a "$LOG"
say "RAM $(free -g | awk '/Mem/{print $2}') GB, cores $(nproc), disk $(df -Pm "$LOCAL" | awk 'NR==2{print $4}') MB free"
setup_colab_data_and_store "$DRIVE_DIR" "$LOCAL" "$KIT" 1 1

TAGS="$(for t in $(seq 0 32 480); do printf 'train_%s_%s ' "$t" $((t + 32)); done)"
need() {
  case $1 in train_*) echo "xcand_x2ext_e0.npy xcand_cf18.npy modA_v2_e0.npy" ;;
             val) echo "xcand_x2ext.npy xcand_x2ext_k4.npy xcand_x2ext_k7.npy xcand_cf18.npy modA_v2.npy" ;;
             test) echo "xcand_x2ext.npy xcand_cf18.npy modA_v2.npy" ;; esac; }
src_of() { case $1 in modA_*) echo "$DRIVE_DIR/store_modA_v2" ;; *) echo "$DRIVE_DIR/store_x2_cf" ;; esac; }
for t in $TAGS val test; do
  for f in $(need "$t"); do
    if [ ! -s "$STORE/$t/$f" ]; then
      s="$(src_of "$f")/$t/$f"
      [ -s "$s" ] || { say "STOP: missing $s"; exit 2; }
      cp "$s" "$STORE/$t/$f.tmp" && mv "$STORE/$t/$f.tmp" "$STORE/$t/$f"
    fi
  done
  [ -s "$STORE/$t/hitem.npy" ] || { say "STOP: no $STORE/$t/hitem.npy"; exit 2; }
done
for t in $TAGS; do [ -s "$STORE/$t/dom_e11.npy" ] && [ -s "$STORE/$t/hold_e11.npy" ] || { say "STOP: no dom_e11 / hold_e11 in $t"; exit 2; }; done
say "feature files ok: store $(du -sh "$STORE" | cut -f1)"

DEV=cpu; nvidia-smi > /dev/null 2>&1 && DEV=cuda
NPROC=$(nproc); export OMP_NUM_THREADS="$NPROC" MKL_NUM_THREADS="$NPROC"
pack() {
  cp -a "$OUT/." "$RUN/out/" 2> /dev/null || true
  ( cd "$OUT" && tar -cf "$LOCAL/results_gbv.tar" $(ls gbv_*.parquet result_gbv_*.json 2> /dev/null) ) || return 0
  if [ -f "$DRIVE_DIR/slot_gbv_results.tar" ]; then cat "$LOCAL/results_gbv.tar" > "$DRIVE_DIR/slot_gbv_results.tar"; say "results -> slot ($(du -h "$LOCAL/results_gbv.tar" | cut -f1))"; fi
}
train() {
  local v=$1; shift
  "$PY" -m gbv.train_gbv --store "$STORE" --out-dir "$OUT" --variants "$v" --device "$DEV" "$@" >> "$LOG" 2>&1
}

if [ ! -f "$LOCAL/gbv_smoke_ok" ]; then
  say "smoke: LightGBM paths"; train x83,lam,bin,sub --smoke --out-dir "$LOCAL/out_gbv_smoke" || { say "STOP: smoke (LightGBM) failed: $(tail -3 "$LOG" | tr '\n' ' ' | cut -c1-400)"; exit 3; }
  say "smoke: MLP path ($DEV)"; train mlp --smoke --out-dir "$LOCAL/out_gbv_smoke" || { say "STOP: smoke (MLP) failed: $(tail -3 "$LOG" | tr '\n' ' ' | cut -c1-400)"; exit 3; }
  say "smoke ok: $(grep -h 'gbvsmoke_.*val' "$LOG" | sed 's/.*gbv [0-9:]*\] //' | cut -c1-90 | tr '\n' ';')"
  touch "$LOCAL/gbv_smoke_ok"
fi

for st in $STAGES; do
  say "stage $st: start"
  train "$st" || { say "STOP: stage $st failed: $(tail -3 "$LOG" | tr '\n' ' ' | cut -c1-400)"; pack; exit 4; }
  say "stage $st: $(grep -h "^\[gbv.*gbv_.*: {'val'" "$LOG" | tail -3 | sed 's/.*\] //' | cut -c1-100 | tr '\n' ';')"
  pack
done
say "GBV ALL DONE"
