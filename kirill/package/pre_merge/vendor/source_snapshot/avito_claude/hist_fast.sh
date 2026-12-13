#!/bin/bash
# Faster test of as-of history stats instead of a full cycle (~1.9 h): short adaptation of main_t4c4 c1 (6000 steps, peak 3e-5)
# on new stats -> fine-tune on val 2 seeds -> same adaptation on old stats as a control -> fine-tune 2 seeds -> compare.
# Takes over from hist_chain.sh: sets its STOP so it exits after building packed_h, without training.
# log logs/hist_fast.log, stop: touch logs/hist_fast.STOP
cd ~/avito_claude
L=logs/hist_fast.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
P=work/tmp/avito_claude/packed; H=work/tmp/avito_claude/packed_h
touch logs/hist_chain.STOP
say "wait for hist_chain"
until grep -qE "STOP|exit|DONE" logs/hist_chain.log; do sleep 30; done
rm -f logs/hist_chain.STOP
[ -f $H/train/c_stats.npy ] && [ -f $P/val/c_stats_h.npy ] || { say "no packed_h, exit"; exit 1; }
while pgrep -f "bash seeds_sid[e].sh" > /dev/null; do sleep 30; done
SRC=runs/main_t4c4/snapshots/c1/model.pt
NETS="ftval_t4c4_s0,ftval_t4c4_s1,seed102_lag/snapshots/c3,ftval_lagc2_s1"
for V in h o; do
  RUN=adapt6k_$V
  PK=$([ $V = h ] && echo $H || echo $P)
  [ -f logs/hist_fast.STOP ] && { say STOP; exit 0; }
  say "train $RUN"
  python3 run_pack.py $PK overnight_t4.py --run $RUN --init $SRC --resume --cycles 1 --cycle-steps 6000 --warmup 300 --peak 3e-5 --seed 47 \
    --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
  say "train $RUN rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-200)"
  for k in 0 1; do
    [ -f logs/hist_fast.STOP ] && { say STOP; exit 0; }
    python3 run_pack.py $PK finetune_t4.py --src $RUN/snapshots/c1 --run ftval_${RUN}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_${RUN}_s$k.log 2>&1
    say "finetune $RUN s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_${RUN}_s$k.log | tail -1)"
    [ -f runs/ftval_${RUN}_s$k/test_scores.npy ] && NETS="$NETS,ftval_${RUN}_s$k"
  done
  python3 compare.py --runs $NETS --max-k 4 --out logs/compare_hfast.md >> logs/compare_hfast.log 2>&1
done
say DONE
