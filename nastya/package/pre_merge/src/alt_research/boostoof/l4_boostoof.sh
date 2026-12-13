#!/usr/bin/env bash
set -uo pipefail
H=${WORK_ROOT:-.}/hack; G=$H/alt_2026-11-25/boostoof; KIT=$G/boostoofkit; PKG=$KIT/sf_2026-11-24/avito-ranker-v8; LOG=$G/l4_boostoof.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
cd "$G" || exit 2
[ "${DRY:-0}" = 1 ] || ls /dev | grep -q nvidia || { say "STOP: no GPU on this server (start the hub server with the L4 profile)"; exit 2; }
free_mb=$(df -Pm hub/ | awk 'NR==2{print $4}'); [ "$free_mb" -ge 300 ] || { say "STOP: only $free_mb MB free on hub/"; exit 2; }
pgrep -f "avito_ranker_v8.train" > /dev/null && { say "STOP: another avito_ranker_v8.train is running on this card"; exit 2; }
. $H/e4age_2026-11-20/env.sh
SRC=$V2_STORE; OV=$G/store
rm -rf "$OV"; mkdir -p "$OV"
for x in "$SRC"/* "$SRC"/.[!.]*; do [ -e "$x" ] && ln -s "$x" "$OV/$(basename "$x")"; done
for t in $(seq 0 32 480); do
  st=train_${t}_$((t + 32)); [ -s "$G/teacher/$st.npy" ] || { say "STOP: no $G/teacher/$st.npy"; exit 2; }
  rm "$OV/$st"; mkdir "$OV/$st"
  for x in "$SRC/$st"/* "$SRC/$st"/.[!.]*; do [ -e "$x" ] && ln -s "$x" "$OV/$st/$(basename "$x")"; done
  ln -s "$G/teacher/$st.npy" "$OV/$st/teacher_e4oof.npy"; ln -s "$G/teacher/$st.json" "$OV/$st/teacher_e4oof.json"
done
export V2_STORE=$OV V2_ART=$G/art PYTHONPATH=$PKG:$PYTHONPATH
mkdir -p "$V2_ART" "$G/logs"
PY=${PYTHON:-$(command -v python)}
"$PY" "$KIT/fingerprint.py" check "$KIT/store_fingerprint_e4oof.json" e4oof > logs/fingerprint.log 2>&1 || { say "STOP: fingerprint: $(head -3 logs/fingerprint.log | tr '\n' ' ')"; exit 3; }
say "$(tail -1 logs/fingerprint.log)"
"$PY" "$KIT/e4oof_guard.py" > logs/guard.log 2>&1 || { say "STOP: $(tail -1 logs/guard.log)"; exit 3; }
say "$(tail -1 logs/guard.log)"
(cd "$KIT/sf_2026-11-24" && "$PY" -m pytest -q -p no:cacheprovider avito-ranker-v8/tests/test_boost.py avito-ranker-v8/tests/test_teacher_ow.py) > logs/tests.log 2>&1 \
  || { say "STOP: tests, see $G/logs/tests.log"; exit 3; }
say "tests: $(tail -1 logs/tests.log)"
[ "${DRY:-0}" = 1 ] && { say "DRY run: checks passed, stopping before the GPU smoke"; exit 0; }
RUN=$PKG/scripts/run_e4.sh; acc=""
for n in ${ACCUMS:-1 2 3}; do
  SF_ACCUM=$n V2_ART=$G/smoke_art WORKERS=4 E4_TRAIN_STORES=train_0_32 bash "$RUN" boost_oof 66 --cycles 1 --max_steps 32 --warmup 5 --ckpt_every 20 \
    --stop_at 20 --tag smoke_boost_oof_s66 --accum "$n" > "logs/smoke_a$n.log" 2>&1
  rm -rf "$G/smoke_art"
  if grep -q "stopped at step 20" "logs/smoke_a$n.log"; then acc=$n; break; fi
  grep -qi "out of memory" "logs/smoke_a$n.log" || { say "STOP: smoke failed (not OOM), see $G/logs/smoke_a$n.log"; exit 4; }
  say "smoke: accum $n out of memory, trying the next"
done
[ -n "$acc" ] || { say "STOP: no accumulation fits"; exit 4; }
grep -q "I585 modules: boost 1.0 over teacher e4oof, own click weight 0.5" "logs/smoke_a$acc.log" || { say "STOP: smoke log does not show boost over e4oof"; exit 4; }
say "smoke ok (accum $acc); training boost_oof_s66"
SF_ACCUM=$acc WORKERS=6 bash "$RUN" boost_oof 66 --accum "$acc" >> logs/train_boost_oof_s66.log 2>&1
grep -q FINAL logs/train_boost_oof_s66.log || { say "FAILED: training, see $G/logs/train_boost_oof_s66.log"; exit 5; }
say "DONE: $(grep -h FINAL logs/train_boost_oof_s66.log | tail -1 | cut -c1-200)"
cd "$V2_ART" && files=$(ls e4_boost_oof_s66_*.parquet result_boost_oof_s66.json 2>/dev/null) && sha256sum $files > SHA256SUMS_boostoof \
  && tar -cf "$G/results_boostoof.tar" $files SHA256SUMS_boostoof -C "$G" logs && say "ALL DONE: results_boostoof.tar $(sha256sum "$G/results_boostoof.tar" | cut -c1-16)"
