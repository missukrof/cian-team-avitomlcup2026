#!/bin/bash
# Fine-tune with the test-like train-to-target gap: aged val stats (train cut 4 days earlier), OOF scored on normal and aged val stats.
# log logs/aged_chain.log
cd ~/avito_claude
L=logs/aged_chain.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
[ -f work/tmp/avito_claude/packed/val/c_stats_aged4.npy ] || { say "aged stats"; python3 aged_stats.py --days 4 >> $L 2>&1; say "aged rc=$?"; }
EV=c_stats.npy,c_stats_aged4.npy
for spec in normal:c_stats.npy aged:c_stats_aged4.npy both:c_stats.npy,c_stats_aged4.npy; do
  tag=${spec%%:*}; fit=${spec#*:}
  for src in main_t4c4/snapshots/c1:c4 night_lag/snapshots/c2:lag; do
    s=${src%%:*}; t=${src##*:}; run=ft7_${t}_${tag}_s0
    [ -f runs/$run/test_scores.npy ] && continue
    say "start $run"
    python3 finetune7.py --src $s --run $run --lr 3e-5 --epochs 1 --seed 0 --fit-val-stats $fit --eval-val-stats $EV >> logs/$run.log 2>&1
    say "$run rc=$? $(grep -o '"finetuned_oof": {[^}]*}' logs/$run.log | tail -1)"
  done
done
say DONE
