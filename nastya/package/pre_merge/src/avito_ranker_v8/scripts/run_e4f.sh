#!/usr/bin/env bash
set -uo pipefail
ROOT=$(pwd)
V8="$ROOT/avito-ranker-v8"
AR_DIR="${E4F_AR_DIR:-$ROOT/avito-ranker}"
AR_CFG="${E4F_AR_CFG:-configs/v1_full_neg40.yaml}"
MODELS_ZIP="${E4F_MODELS_ZIP:-$ROOT/fm_fx_models.zip}"
MODELS_SHA=04021a4af9677cabb880fca3377ff299015e90f9744d6c40b9c7db707388ab0c
SRC="${E4F_SRC:-$ROOT/e4f_src}"
WORKERS="${E4F_WORKERS:-6}"
SEED="${E4F_SEED:-30}"
LOG="$ROOT/logs"; mkdir -p "$LOG"
say() { printf "[%s] %s\n" "$(date -Is)" "$*" | tee -a "$LOG/e4f_driver.log"; }
[ "${E4F_GO:-0}" = 1 ] || { echo "set E4F_GO=1 to launch"; exit 2; }

fail=0
[ "$(sha256sum "$MODELS_ZIP" | cut -d' ' -f1)" = "$MODELS_SHA" ] || { say "E4F FAILED: fm_fx_models.zip sha mismatch"; fail=1; }
free=$(df -Pm "$ROOT" | awk 'NR==2{print $4}'); [ "$free" -ge 8000 ] || { say "E4F FAILED: only $free MB free (need 8000)"; fail=1; }
(cd "$AR_DIR" && .venv/bin/avito-ranker --config "$AR_CFG" fm-inputs --help >/dev/null 2>&1) || { say "E4F FAILED: no fm-inputs in $AR_DIR"; fail=1; }
(cd "$V8" && PYTHONPATH=.:../avito-ranker-v7:../avito-ranker-v2 ../avito-ranker-v2/.venv/bin/python -m pytest -q tests/test_future.py -p no:cacheprovider \
  >> "$LOG/e4f_tests.log" 2>&1) || { say "E4F FAILED: tests, see logs/e4f_tests.log"; fail=1; }
[ $fail = 0 ] || exit 1
say "E4F start: seed $SEED, workers $WORKERS, ${free} MB free"

MD="$ROOT/fm_fx_models"; mkdir -p "$MD" && python3 -m zipfile -e "$MODELS_ZIP" "$MD"
if [ ! -f "$SRC/fx.json" ]; then
  (cd "$AR_DIR" && .venv/bin/avito-ranker --config "$AR_CFG" fm-inputs --models "$MD/f0,$MD/f1,$MD/f2" --out "$SRC" --all-rows \
     --workers "$WORKERS" --seed 0) >> "$LOG/e4f_inputs.log" 2>&1 || { say "E4F FAILED: fm-inputs, see logs/e4f_inputs.log"; exit 1; }
fi
say "E4F inputs: $(du -sh "$SRC" | cut -f1)"

(cd "$V8" && V2_STORE="${V2_STORE:-$ROOT/avito-ranker-v2/store}" PYTHONPATH=.:../avito-ranker-v7:../avito-ranker-v2 \
  ../avito-ranker-v2/.venv/bin/python -m avito_ranker_v8.future --src "$SRC") >> "$LOG/e4f_future.log" 2>&1 \
  || { say "E4F FAILED: future.npy, see logs/e4f_future.log"; exit 1; }
say "E4F future.npy: $(grep -c present "$LOG/e4f_future.log") stores, lowest $(grep -o 'present [0-9.]*' "$LOG/e4f_future.log" | sort -k2 -n | head -1)"

WORKERS=6 E4_TRAIN_STORES=train_0_32 bash "$V8/scripts/run_e4.sh" stats_calibrated "$SEED" --future --cycles 1 --max_steps 300 \
  --warmup 5 --ckpt_every 200 --stop_at 200 --tag smoke_e4f > "$LOG/smoke_e4f.log" 2>&1
grep -q "stopped at step 200" "$LOG/smoke_e4f.log" || { say "E4F FAILED: smoke, see logs/smoke_e4f.log"; exit 1; }
say "E4F smoke ok"

command -v nvidia-cuda-mps-control >/dev/null && nvidia-cuda-mps-control -d 2>/dev/null || true
WORKERS=6 bash "$V8/scripts/run_e4.sh" stats_calibrated "$SEED" --future --tag "stats_calibrated_future_s$SEED" \
  > "$LOG/train_e4f_s$SEED.log" 2>&1 & p1=$!
WORKERS=6 bash "$V8/scripts/run_e4.sh" stats_calibrated "$SEED" --tag "stats_calibrated_ctrl_s$SEED" \
  > "$LOG/train_e4ctrl_s$SEED.log" 2>&1 & p2=$!
say "E4F TRAIN future pid $p1, control pid $p2"
wait $p1; r1=$?; wait $p2; r2=$?
say "E4F DONE: future exit $r1: $(grep -h FINAL "$LOG/train_e4f_s$SEED.log" | tail -1 | cut -c1-200)"
say "E4F DONE: control exit $r2: $(grep -h FINAL "$LOG/train_e4ctrl_s$SEED.log" | tail -1 | cut -c1-200)"

ART="${V2_ART:-$V8/e4_artifacts}"
cd "$ART" && ls e4_stats_calibrated_{future,ctrl}_s"$SEED"_*.parquet model_stats_calibrated_{future,ctrl}_s"$SEED".pt 2>/dev/null \
  | xargs sha256sum > "$ROOT/SHA256SUMS_e4f" && tar -cf "$ROOT/results_e4f.tar" $(cut -d' ' -f3 "$ROOT/SHA256SUMS_e4f") \
  -C "$ROOT" logs SHA256SUMS_e4f && say "E4F results: $ROOT/results_e4f.tar" || say "E4F FAILED: results packing"
