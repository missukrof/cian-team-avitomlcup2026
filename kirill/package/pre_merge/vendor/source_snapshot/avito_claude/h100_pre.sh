#!/bin/bash
# H100 05.11 ~16:00: self-supervised pretraining, then the ranking line from it.
# Phase 1 (15000 steps, --rank-w 0: no ranking loss; history SSL on train + val/test histories, nce 1.0, mlm 0.3 default):
#   pre1_mask - v10 masking (15% + span 1-8 on half of sequences), overnight2p.py
#   pre2_cut  - next-k from a random cut depth on every sequence (fable_train_nn_v11, --cut 1.0), overnight3p.py
# Phase 2: seed108 recipe (--nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4, 3 cycles) with --init from the phase-1 snapshot:
#   seed117_pre1_nce3, seed118_pre2_nce3; compare with seed108_ssl_nce3 0.37542 / 0.37976 / 0.38293 and seed115_ssl_nce3 0.37608 at 6000/12000/18000.
# log logs/h100_pre.log, stop before phase 2: touch logs/h100_pre.STOP
cd ~/avito_claude
L=logs/h100_pre.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
COMMON="--train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume"
pipe() {  # pipe PRE SCRIPT SEED_PRE EXTRA RUN2 SEED2
  local pre=$1 scr=$2 s1=$3 extra=$4 run2=$5 s2=$6
  say "start $pre ($scr $extra)"
  $PY $scr --run $pre --seed $s1 --cycles 1 --cycle-steps 15000 $COMMON --rank-w 0 --nce 1.0 --span 0.5 --ssl-extra val,test --ssl-every 2 $extra >> logs/$pre.log 2>&1
  say "exit $pre rc=$?"
  [ -f runs/$pre/snapshots/c1/model.pt ] || { say "no snapshot $pre"; return; }
  [ -f logs/h100_pre.STOP ] && { say STOP; return; }
  say "start $run2 init $pre"
  $PY overnight2.py --run $run2 --seed $s2 --cycles 3 $COMMON --init runs/$pre/snapshots/c1/model.pt \
    --nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 >> logs/$run2.log 2>&1
  say "exit $run2 rc=$? $(grep -h '"snapshot"' runs/$run2/train.jsonl | grep -o '"val_all": [0-9.]*' | tr '\n' ' ')"
}
pipe pre1_mask overnight2p.py 201 "" seed117_pre1_nce3 117 &
pipe pre2_cut overnight3p.py 202 "--cut 1.0" seed118_pre2_nce3 118 &
wait
say DONE
