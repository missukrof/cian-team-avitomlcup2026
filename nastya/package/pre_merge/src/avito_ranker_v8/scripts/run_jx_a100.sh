#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
runner="$here/run_e4.sh"
mkdir -p logs
say() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
trap 'say "FAILED at line $LINENO (exit $?)"' ERR
"${PYTHON:?set PYTHON}" -m pytest -q "$here/../tests/test_joint.py" > logs/jx_tests.log 2>&1 || { say "tests failed, see logs/jx_tests.log"; exit 3; }
say "tests passed under $("$PYTHON" -c 'import torch; print(torch.__version__)')"
smoke() {
  V2_ART="$V2_ART/smoke_jx_$1" WORKERS=4 E4_TRAIN_STORES=${SMOKE_STORE:-train_0_32} bash "$runner" joint_free 17 \
    --budget "$1" --cycles 1 --max_steps 32 --warmup 5 --ckpt_every 20 --stop_at 20 >> logs/smoke_jx.log 2>&1
}
budget=90000
say "SMOKE budget $budget"
if ! smoke "$budget"; then
  grep -qi 'out of memory' logs/smoke_jx.log || { say "smoke failed for another reason"; exit 4; }
  budget=70000; say "SMOKE RETRY budget $budget"; smoke "$budget"
fi
grep -q 'stopped at step 20' logs/smoke_jx.log
if grep -qi 'non-finite' logs/smoke_jx.log; then say "non-finite updates in smoke"; exit 5; fi
nvidia-smi --query-gpu=memory.used,memory.total --format=csv | tee -a logs/smoke_jx.log
pids=()
say "TRAIN joint_free_s17 budget $budget"
WORKERS=6 bash "$runner" joint_free 17 --budget "$budget" >> logs/train_joint_free_s17.log 2>&1 & pids+=($!)
if [ "${JX_SHARED:-0}" = 1 ]; then
  say "TRAIN joint_shared_s17 budget $budget (parallel)"
  WORKERS=6 bash "$runner" joint_shared 17 --budget "$budget" >> logs/train_joint_shared_s17.log 2>&1 & pids+=($!)
fi
printf '%s\n' "${pids[@]}" > logs/jx_train.pids
for p in "${pids[@]}"; do wait "$p"; done
say "DONE"; grep -h "FINAL" logs/train_joint_*_s17.log
