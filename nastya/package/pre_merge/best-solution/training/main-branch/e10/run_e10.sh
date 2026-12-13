#!/usr/bin/env bash
set -uo pipefail
H=${WORK_ROOT:-.}/hack; G=$H/e10_2026-11-24
REPO_PKG=${REPO_PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}
if [ ! -d "$G/avito-ranker-v8" ]; then
  mkdir -p "$G" && cp -r "$REPO_PKG/pre_merge/src/avito_ranker_v8" "$G/avito-ranker-v8" \
    && patch -s -p1 -d "$G/avito-ranker-v8" < "$REPO_PKG/pre_merge/variants/e10/avito_ranker_v8_e10.patch" || exit 1
fi
cd "$G" || exit 1
. "$H/e4age_2026-11-20/env.sh"
export V2_ART=$G/artifacts PYTHONPATH=$G/avito-ranker-v8${PYTHONPATH:+:$PYTHONPATH}
mkdir -p logs "$V2_ART"
LOG=$G/logs/e10_driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
SEED=${E10_SEED:-80}; TAG=e10_s$SEED
runner=$G/avito-ranker-v8/scripts/run_e4.sh
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9; }
gate() {
  while :; do
    if [ "$(gpu_free_mb)" -ge 70000 ] && [ "$(pgrep -f 'avito_ranker_v8.valft' | wc -l)" -eq 0 ]; then
      sleep 120
      [ "$(gpu_free_mb)" -ge 70000 ] && [ "$(pgrep -f 'avito_ranker_v8.valft' | wc -l)" -eq 0 ] && return
    fi
    sleep 300
  done
}
"$PYTHON" -m pytest -q -p no:cacheprovider avito-ranker-v8/tests/test_e10.py avito-ranker-v8/tests/test_e9.py avito-ranker-v8/tests/test_s9.py \
  > logs/e10_tests.log 2>&1 || { say "E10 FAILED: tests, see logs/e10_tests.log"; exit 3; }
say "E10 tests: $(tail -1 logs/e10_tests.log); waiting for a free H100 (>= 70 GB)"
if ! { [ -f "$V2_ART/result_$TAG.json" ] && grep -q FINAL "logs/train_$TAG.log" 2>/dev/null; }; then
  gate
  say "E10 GPU free ($(gpu_free_mb) MB): smoke"
  V2_ART=$V2_ART/smoke_$TAG WORKERS=4 E4_TRAIN_STORES=train_0_32 bash "$runner" e10 "$SEED" --cycles 1 --max_steps 32 \
    --warmup 5 --ckpt_every 20 --stop_at 20 --tag "smoke_$TAG" > "logs/smoke_$TAG.log" 2>&1
  grep -q "stopped at step 20" "logs/smoke_$TAG.log" || { say "E10 FAILED: smoke, see logs/smoke_$TAG.log"; exit 5; }
  grep -q "E9 complement (I554): complement 1.0" "logs/smoke_$TAG.log" && grep -q "S9 modules (I530): sibling=True, group_tokens=96" \
    "logs/smoke_$TAG.log" || { say "E10 FAILED: smoke without the complement / S9 module lines"; exit 5; }
  rm -rf "$V2_ART/smoke_$TAG"
  for try in $(seq 1 20); do
    say "E10 TRAIN $TAG (try $try)"
    WORKERS=6 bash "$runner" e10 "$SEED" --resume >> "logs/train_$TAG.log" 2>&1
    grep -q FINAL "logs/train_$TAG.log" && break
    tail -50 "logs/train_$TAG.log" | grep -qi "out of memory" || { say "E10 FAILED: training (not OOM), see logs/train_$TAG.log"; exit 6; }
    say "E10 $TAG: CUDA out of memory - waiting for the GPU, then resume from the checkpoint"
    gate
  done
  grep -q FINAL "logs/train_$TAG.log" || { say "E10 FAILED: 20 tries"; exit 6; }
fi
say "E10 DONE $TAG: $(grep -h FINAL "logs/train_$TAG.log" | tail -1 | cut -c1-220)"
cd "$V2_ART"
files=$(ls e5_"$TAG"_*.parquet e5c_"$TAG"_*.parquet e5j_"$TAG"_*.parquet "model_$TAG.pt" "result_$TAG.json" 2>/dev/null)
sha256sum $files > SHA256SUMS_e10
tar -cf "$G/results_e10.tar" $files SHA256SUMS_e10 -C "$G" logs
say "E10 ALL DONE ($TAG): results_e10.tar $(sha256sum "$G/results_e10.tar" | cut -c1-16)"
