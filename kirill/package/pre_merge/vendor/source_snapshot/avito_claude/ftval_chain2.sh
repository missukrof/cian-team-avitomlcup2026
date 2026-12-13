#!/bin/bash
# Mode grid: lr/epochs on scr_recent_lag c1. Mode apply: lr 3e-5, 1 epoch on the other ensemble nets. Log: logs/ftval_chain2_<mode>.log
cd ~/avito_claude
L=logs/ftval_chain2_$1.log
run() { echo "$(date +%T) start $1" >> $L; python3 finetune4.py --src $2 --run $1 "${@:3}" >> logs/$1.log 2>&1; echo "$(date +%T) end $1 rc=$?" >> $L; }
if [ "$1" = grid ]; then
  run ftval_lag_lr3_e2 scr_recent_lag/snapshots/c1 --lr 3e-5 --epochs 2
  run ftval_lag_lr10_e1 scr_recent_lag/snapshots/c1 --lr 1e-4 --epochs 1
  run ftval_lag_lr3_e3 scr_recent_lag/snapshots/c1 --lr 3e-5 --epochs 3
else
  run ftval_mainc3_lr3_e1 night_dcn_mlm/snapshots/c3 --lr 3e-5 --epochs 1
  run ftval_s101c2_lr3_e1 seed101_lag/snapshots/c2 --lr 3e-5 --epochs 1
  run ftval_s102c2_lr3_e1 seed102_lag/snapshots/c2 --lr 3e-5 --epochs 1
fi
echo "$(date +%T) ALL DONE" >> $L
