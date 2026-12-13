#!/bin/bash
# Val fine-tune series 3: lr on main c3, seed spread, main c2, seed102 c3. Two parallel lanes. Log: logs/ftval_chain3_<lane>.log
cd ~/avito_claude
L=logs/ftval_chain3_$1.log
run() { echo "$(date +%T) start $1" >> $L; python3 finetune4.py --src $2 --run $1 "${@:3}" >> logs/$1.log 2>&1; echo "$(date +%T) end $1 rc=$?" >> $L; }
if [ "$1" = a ]; then
  run ftval_mainc3_lr1_e1 night_dcn_mlm/snapshots/c3 --lr 1e-5 --epochs 1
  run ftval_mainc3_lr2_e1 night_dcn_mlm/snapshots/c3 --lr 2e-5 --epochs 1
  run ftval_mainc3_lr5_e1 night_dcn_mlm/snapshots/c3 --lr 5e-5 --epochs 1
else
  run ftval_mainc3_lr3_e1_s1 night_dcn_mlm/snapshots/c3 --lr 3e-5 --epochs 1 --seed 1
  run ftval_mainc2_lr3_e1 night_dcn_mlm/snapshots/c2 --lr 3e-5 --epochs 1
  run ftval_s102c3_lr3_e1 seed102_lag/snapshots/c3 --lr 3e-5 --epochs 1
fi
echo "$(date +%T) ALL DONE" >> $L
