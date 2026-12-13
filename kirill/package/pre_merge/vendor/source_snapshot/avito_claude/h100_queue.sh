#!/bin/bash
# H100 queue: main run cycles 2-3 (old stats) -> fork from c1 with time-lagged stats (2 cycles) -> recency fine-tunes of
# both final snapshots on train days >= 11 -> val table and submissions. Each training step retries a few times on crash.
cd ~/avito_claude
exec 9>work/tmp/avito_queue.lock
flock -n 9 || exit 0
L=logs/h100_queue.log
say() { echo "$(date +%T) $*" >> $L; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say restored
PY=/opt/conda/bin/python
run() {  # run NAME ARGS...: retry until runs/NAME/DONE
  local name=$1; shift
  for i in 1 2 3 4; do
    [ -f runs/$name/DONE ] && break
    say "start $name try $i"
    $PY overnight.py --run $name "$@" >> logs/$name.log 2>&1
    say "exit $name rc=$?"
    sleep 20
  done
  [ -f runs/$name/DONE ] || { say "FAILED $name"; return 1; }
}
run night_dcn_mlm --init runs/f1_dcn_mlm_s31/model.pt --resume --cycles 3 --amp bf16
run night_lag --init runs/night_dcn_mlm/snapshots/c1/model.pt --resume --cycles 2 --peak 2.1e-4 --train-stats c_stats_lag.npy --local-only --amp bf16
REC="--cycles 1 --cycle-steps 6000 --peak 1e-4 --warmup 300 --train-from-day 11 --eval-every 3000 --local-only --amp bf16 --seed 51"
run rec_old_c3 --init runs/night_dcn_mlm/snapshots/c3/model.pt $REC
run rec_lag_c2 --init runs/night_lag/snapshots/c2/model.pt $REC --train-stats c_stats_lag.npy
say "blends"
M=night_dcn_mlm/snapshots; G=night_lag/snapshots
for spec in "rec_old_c3/snapshots/c1:1 recold" "rec_lag_c2/snapshots/c1:1 reclag" "rec_old_c3/snapshots/c1:1,rec_lag_c2/snapshots/c1:1 recboth" \
            "$M/c2:1,$M/c3:1 main23" "$G/c1:1,$G/c2:1 lag12" "rec_old_c3/snapshots/c1:2,rec_lag_c2/snapshots/c1:2,$M/c3:1,$G/c2:1 all"; do
  set -- $spec
  W=$(echo $1 | tr ',' '\n' | awk -F: '{s+=$2} END {print s}')
  echo "== $2 $1" >> logs/h100_blends.log
  $PY blend.py --runs $1 --extra ext/codex_v11.parquet:$W --out h100_${2}_nn05_v11_05 2>&1 | grep -E "val_all|WROTE|Error" >> logs/h100_blends.log
done
mkdir -p ${SHARED:-$HOME/shared}/kirill/avito_night2/submissions ${SHARED:-$HOME/shared}/kirill/avito_night2/runs_h100
cp submissions/h100_* ${SHARED:-$HOME/shared}/kirill/avito_night2/submissions/
for r in night_lag rec_old_c3 rec_lag_c2; do cp -r runs/$r ${SHARED:-$HOME/shared}/kirill/avito_night2/runs_h100/; done
say "queue done"
