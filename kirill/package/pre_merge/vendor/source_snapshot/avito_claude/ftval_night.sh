#!/bin/bash
# Night: as each snapshot appears, fine-tune it on val (lr 3e-5, 1 epoch; seeds 0 and 1), then compare everything.
# Log: logs/ftval_night.log, table logs/compare_night.md. Stop: touch logs/ftval_night.STOP
cd ~/avito_claude
L=logs/ftval_night.log
DEADLINE=$(( $(date +%s) + 13*3600 ))
say() { echo "$(date +%T) $*" >> $L; }
ft() { [ -f runs/$1/test_scores.npy ] && return; say "start $1"; python3 finetune4.py --src $2 --run $1 --lr 3e-5 --epochs 1 --seed $3 >> logs/$1.log 2>&1; say "end $1 rc=$?"; }
DONE=""
for spec in seed101_lag/snapshots/c3:s101c3 seed102_lag_rec/snapshots/c1:s102rec seed101_lag_rec/snapshots/c1:s101rec \
            night_lag/snapshots/c1:lagc1 night_lag/snapshots/c2:lagc2 rec_old_c3/snapshots/c1:recold rec_lag_c2/snapshots/c1:reclag; do
  src=${spec%%:*}; tag=${spec##*:}
  until [ -f runs/$src/test_scores.npy ] || [ $(date +%s) -gt $DEADLINE ] || [ -f logs/ftval_night.STOP ]; do sleep 60; done
  [ -f logs/ftval_night.STOP ] && { say "STOP"; exit 0; }
  [ -f runs/$src/test_scores.npy ] || { say "skip $src (not ready by deadline)"; continue; }
  sleep 30
  ft ftval_${tag}_lr3_e1 $src 0
  ft ftval_${tag}_lr3_e1_s1 $src 1
  DONE="$DONE,ftval_${tag}_lr3_e1,ftval_${tag}_lr3_e1_s1,$src"
done
say "compare"
python3 compare.py --runs ftval_mainc3_lr3_e1,ftval_mainc3_lr3_e1_s1,seed102_lag/snapshots/c3$DONE --max-k 3 --out logs/compare_night.md > /dev/null 2>&1
say "ALL DONE"
