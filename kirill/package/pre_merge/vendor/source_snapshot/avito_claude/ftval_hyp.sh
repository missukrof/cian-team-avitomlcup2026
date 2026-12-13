#!/bin/bash
# Hypotheses on val fine-tuning of main c3 (reference ftval_mainc3_lr3_e1 0.38557, seed 1 0.38565). Lanes a/b. Log: logs/ftval_hyp_<lane>.log
cd ~/avito_claude
L=logs/ftval_hyp_$1.log
M=night_dcn_mlm/snapshots/c3
run() { echo "$(date +%T) start $1" >> $L; python3 finetune5.py --src $M --run $1 "${@:2}" >> logs/$1.log 2>&1; echo "$(date +%T) end $1 rc=$?" >> $L; }
if [ "$1" = a ]; then
  run hyp_top2_lr1e4 --params top2 --lr 1e-4
  run hyp_head_lr3e4 --params head --lr 3e-4
  run hyp_frac05 --lr 3e-5 --frac 0.5
else
  run hyp_bce01 --lr 3e-5 --bce 0.1
  run hyp_nodrop --lr 3e-5 --no-dropout
  run hyp_top2_lr3e5 --params top2 --lr 3e-5
fi
echo "$(date +%T) ALL DONE" >> $L
