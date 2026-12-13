#!/bin/bash
# Extra fine-tune seeds while hist_chain builds stats (GPU otherwise idle): lag c2 seeds 2,3 and main c4 seeds 2,3, for seed averaging.
# log logs/seeds_side.log, stop: touch logs/seeds_side.STOP
cd ~/avito_claude
L=logs/seeds_side.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
for k in 2 3; do
  [ -f logs/seeds_side.STOP ] && { say STOP; exit 0; }
  python3 finetune4.py --src night_lag/snapshots/c2 --run ftval_lagc2_s$k --lr 3e-5 --epochs 1 --seed $k --train-stats c_stats_lag.npy >> logs/ftval_lagc2_s$k.log 2>&1
  say "lagc2 s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_lagc2_s$k.log | tail -1)"
  [ -f logs/seeds_side.STOP ] && { say STOP; exit 0; }
  python3 finetune_t4.py --src main_t4c4/snapshots/c1 --run ftval_t4c4_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_t4c4_s$k.log 2>&1
  say "t4c4 s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_t4c4_s$k.log | tail -1)"
done
say DONE
