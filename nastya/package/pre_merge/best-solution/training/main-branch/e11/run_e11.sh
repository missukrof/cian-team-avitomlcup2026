#!/usr/bin/env bash
set -uo pipefail
H=${WORK_ROOT:-.}/hack; G=$H/e11_2026-11-26
REPO_PKG=${REPO_PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}
if [ ! -d "$G/avito-ranker-v8" ]; then
  mkdir -p "$G" && cp -r "$REPO_PKG/pre_merge/src/avito_ranker_v8" "$G/avito-ranker-v8" || exit 1
fi
cd "$G" || exit 1
. "$H/e4age_2026-11-20/env.sh"
: "${V2_STORE:?env.sh must export V2_STORE}" "${PYTHON:?env.sh must export PYTHON}"
export V2_ART=$G/artifacts PYTHONPATH=$G/avito-ranker-v8${PYTHONPATH:+:$PYTHONPATH}
mkdir -p logs "$V2_ART"
LOG=$G/logs/e11_driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
SEED=${E11_SEED:-82}; TAG=e11_s$SEED
TABLE=${E11_TABLE:-$H/alt_2026-11-25/interface/train_dom.parquet}
NEED=${E11_MIN_FREE_MB:-21000}
export E11_DOM=e11 E11_OW=e11 E11_HOLD=e11 E11_ACCUM=${E11_ACCUM:-3}
runner=$G/avito-ranker-v8/scripts/run_e4.sh
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
gate() {
  while :; do
    if [ "$(gpu_free_mb)" -ge "$NEED" ]; then sleep 120; [ "$(gpu_free_mb)" -ge "$NEED" ] && return; fi
    sleep 300
  done
}
free_mb=$(df -m "$G" | awk 'NR==2{print $4}')
[ "$free_mb" -ge 1500 ] || { say "E11 FAILED: only ${free_mb} MB free on the disk (needs ~1.3 GB of artifacts)"; exit 2; }
"$PYTHON" -m pytest -q -p no:cacheprovider avito-ranker-v8/tests/test_e11.py avito-ranker-v8/tests/test_e10.py \
  avito-ranker-v8/tests/test_accum_exact.py > logs/e11_tests.log 2>&1 || { say "E11 FAILED: tests, see logs/e11_tests.log"; exit 3; }
say "E11 tests: $(tail -1 logs/e11_tests.log)"
if [ ! -f "$V2_STORE/domain_e11.json" ]; then
  [ -f "$TABLE" ] || { say "E11 FAILED: detector table $TABLE not found (set E11_TABLE)"; exit 4; }
  "$PYTHON" -m avito_ranker_v8.domain e11 "$TABLE" --col pc --order_col p --order_name e11 --holdout "${E11_HOLDOUT:-30000}" \
    --hold_min 0.9 --hold_name e11 > logs/e11_tables.log 2>&1 || { say "E11 FAILED: tables, see logs/e11_tables.log"; exit 4; }
fi
say "E11 tables: $(tail -1 logs/e11_tables.log 2>/dev/null | cut -c1-200)"
if [ -n "${E11_XHIST:-}" ] && [ ! -f "$V2_STORE/xhist_${E11_XHIST}.json" ]; then
  "$PYTHON" -m avito_ranker_v8.xhist "$E11_XHIST" --xlen "${E11_XLEN:-128}" > logs/e11_xhist.log 2>&1 \
    || { say "E11 FAILED: recovered history, see logs/e11_xhist.log"; exit 4; }
  say "E11 recovered history: $(grep -h ' val: ' logs/e11_xhist.log | tail -1 | cut -c1-200)"
fi
if ! { [ -f "$V2_ART/result_$TAG.json" ] && grep -q FINAL "logs/train_$TAG.log" 2>/dev/null; }; then
  say "E11 waiting for a free card (>= $NEED MB)"
  gate
  say "E11 GPU free ($(gpu_free_mb) MB): smoke"
  V2_ART=$V2_ART/smoke_$TAG WORKERS=4 E4_TRAIN_STORES=train_0_32 bash "$runner" e11 "$SEED" --cycles 1 --max_steps 32 \
    --warmup 5 --ckpt_every 20 --tag "smoke_$TAG" > "logs/smoke_$TAG.log" 2>&1
  grep -q "FINAL (ema)" "logs/smoke_$TAG.log" && grep -q "hold-out e5j: " "logs/smoke_$TAG.log" \
    || { say "E11 FAILED: smoke (no FINAL / hold-out lines), see logs/smoke_$TAG.log"; exit 5; }
  grep -q "E11 data recipe (I616): domain e11" "logs/smoke_$TAG.log" && grep -q "cool-down from step" "logs/smoke_$TAG.log" \
    && grep -q "holdout e11: " "logs/smoke_$TAG.log" && grep -q "E9 complement (I554): complement 1.0" "logs/smoke_$TAG.log" \
    && grep -q "S9 modules (I530): sibling=True, group_tokens=96" "logs/smoke_$TAG.log" \
    || { say "E11 FAILED: smoke without the E11 / complement / S9 module lines"; exit 5; }
  rm -rf "$V2_ART/smoke_$TAG"
  for try in $(seq 1 24); do
    say "E11 TRAIN $TAG (try $try, accum $E11_ACCUM)"
    WORKERS=6 bash "$runner" e11 "$SEED" --resume >> "logs/train_$TAG.log" 2>&1
    grep -q FINAL "logs/train_$TAG.log" && break
    tail -50 "logs/train_$TAG.log" | grep -qi "out of memory" || { say "E11 FAILED: training (not OOM), see logs/train_$TAG.log"; exit 6; }
    [ "$E11_ACCUM" -lt 6 ] && export E11_ACCUM=$((E11_ACCUM + 1))
    say "E11 $TAG: CUDA out of memory - waiting for the card, then resume with accum $E11_ACCUM"
    gate
  done
  grep -q FINAL "logs/train_$TAG.log" || { say "E11 FAILED: 24 tries"; exit 6; }
fi
say "E11 DONE $TAG: $(grep -h FINAL "logs/train_$TAG.log" | tail -1 | cut -c1-220)"
say "E11 hold-out: $(grep -h 'hold-out e5' "logs/train_$TAG.log" | tail -3 | cut -c1-120 | tr '\n' ' ')"
cd "$V2_ART"
rm -f "model_${TAG}"_c[1-4].pt
files=$(ls e5_"$TAG"_*.parquet e5c_"$TAG"_*.parquet e5j_"$TAG"_*.parquet "model_$TAG.pt" "result_$TAG.json" 2>/dev/null)
sha256sum $files > SHA256SUMS_e11
tar -cf "$G/results_e11.tar" $files SHA256SUMS_e11 -C "$G" logs -C "$V2_STORE" domain_e11.json
say "E11 ALL DONE ($TAG): results_e11.tar $(sha256sum "$G/results_e11.tar" | cut -c1-16)"
