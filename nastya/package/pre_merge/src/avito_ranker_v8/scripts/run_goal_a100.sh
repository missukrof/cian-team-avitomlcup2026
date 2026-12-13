#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
runner="$here/run_e4.sh"
mkdir -p logs
say() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a logs/goal_driver.log; }
trap 'say "FAILED at line $LINENO (exit $?)"' ERR
: "${PYTHON:?}" "${V2_STORE:?}" "${V2_ART:?}"
test -f "$V2_STORE/.crosspop_done" || { say "POP6 cache missing in $V2_STORE (E4 needs it)"; exit 2; }
"$PYTHON" -m pytest -q "$here/../tests" > logs/goal_tests.log 2>&1 || { say "v8 tests failed, see logs/goal_tests.log"; exit 3; }
say "tests passed"
smoke() {
  V2_ART="$V2_ART/smoke_$1_$3" WORKERS=4 E4_TRAIN_STORES=${SMOKE_STORE:-train_0_32} bash "$runner" "$1" "$2" \
    --budget "$3" --cycles 1 --max_steps 32 --warmup 5 --ckpt_every 20 --stop_at 20 >> "logs/smoke_$1.log" 2>&1
}
pick_budget() {
  if smoke "$1" "$2" 90000; then echo 90000; return; fi
  grep -qi 'out of memory' "logs/smoke_$1.log" || { say "smoke $1 failed for another reason"; exit 4; }
  smoke "$1" "$2" 70000 && echo 70000
}
train() {
  WORKERS=6 bash "$runner" "$1" "$2" --budget "$3" >> "logs/train_$1_s$2.log" 2>&1 &
}
b_e4=$(pick_budget stats_calibrated 18) || true
[ -n "$b_e4" ] || { say "E4 smoke failed, see logs/smoke_stats_calibrated.log"; exit 4; }
say "E4 smoke ok, budget $b_e4"
b_jx=$(pick_budget joint_free 17) || true
[ -n "$b_jx" ] || { say "JX smoke failed, see logs/smoke_joint_free.log"; exit 4; }
say "JX smoke ok, budget $b_jx"
train joint_free 17 "$b_jx"; p_jx=$!; say "TRAIN joint_free_s17 pid $p_jx"
train stats_calibrated 18 "$b_e4"; p_e4=$!; say "TRAIN stats_calibrated_s18 pid $p_e4"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv | tee -a logs/goal_driver.log || true
wait "$p_e4"; say "DONE stats_calibrated_s18: $(grep -h FINAL logs/train_stats_calibrated_s18.log | tail -1)"
train stats_calibrated 19 "$b_e4"; p_e4b=$!; say "TRAIN stats_calibrated_s19 pid $p_e4b"
wait "$p_jx"; say "DONE joint_free_s17: $(grep -h FINAL logs/train_joint_free_s17.log | tail -1)"
wait "$p_e4b"; say "DONE stats_calibrated_s19: $(grep -h FINAL logs/train_stats_calibrated_s19.log | tail -1)"
ls -la "$V2_ART"/e4_stats_calibrated_s1[89]_*.parquet "$V2_ART"/jx_joint_free_s17_*.parquet | tee -a logs/goal_driver.log
say "ALL DONE - pull the member files and judge on the laptop"
