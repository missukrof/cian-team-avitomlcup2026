#!/bin/bash
# Fine-tuning on val labels (cross-fit by halves of val), variants on the best single nets. Log: logs/ftval_chain.log
cd ~/avito_claude
L=logs/ftval_chain.log
run() { echo "$(date +%T) start $1" >> $L; python3 finetune4.py --src $2 --run $1 "${@:3}" >> logs/$1.log 2>&1; echo "$(date +%T) end $1 rc=$?" >> $L; grep -h '"finetuned_oof"' logs/$1.log | cut -c1-400 >> $L; }
run ftval_lag_e1 scr_recent_lag/snapshots/c1 --lr 1e-5 --epochs 1
run ftval_lag_e2 scr_recent_lag/snapshots/c1 --lr 1e-5 --epochs 2
run ftval_lag_e1_tr3 scr_recent_lag/snapshots/c1 --lr 1e-5 --epochs 1 --train-days 3 --train-feeds 30000 --train-stats c_stats_lag.npy
run ftval_lag_lr3_e1 scr_recent_lag/snapshots/c1 --lr 3e-5 --epochs 1
echo "$(date +%T) ALL DONE" >> $L
