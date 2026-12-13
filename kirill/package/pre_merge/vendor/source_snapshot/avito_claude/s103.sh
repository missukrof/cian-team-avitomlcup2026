#!/bin/bash
# H100 04.11 evening: fresh lag-stats line seed 103 (same config as seed102_lag, 3 one-epoch cycles), fine-tune c3 on val (2 seeds),
# compare against the best blend. log logs/s103.log, stop: touch logs/s103.STOP (checked between steps only)
cd ~/avito_claude
L=logs/s103.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
say "train seed103_lag"
python3 overnight_t4.py --run seed103_lag --resume --cycles 3 --seed 103 --train-stats c_stats_lag.npy --amp bf16 --local-only --workers 8 >> logs/seed103_lag.log 2>&1
say "train rc=$? $(grep -h '"snapshot"' runs/seed103_lag/train.jsonl | cut -c1-90 | tr '\n' ' ')"
[ -f logs/s103.STOP ] && { say STOP; exit 0; }
for c in 3 2; do
  [ -f runs/seed103_lag/snapshots/c$c/model.pt ] || continue
  for k in 0 1; do
    python3 finetune_t4.py --src seed103_lag/snapshots/c$c --run ftval_s103c${c}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_s103c${c}_s$k.log 2>&1
    say "finetune ftval_s103c${c}_s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_s103c${c}_s$k.log | tail -1)"
  done
  break
done
NETS="ftval_lagc2_s0,ftval_lagc2_s1,ftval_t4c4_s0,ftval_t4c4_s1,seed102_lag/snapshots/c3"
for r in seed103_lag/snapshots/c3 ftval_s103c3_s0 ftval_s103c3_s1; do [ -f runs/$r/test_scores.npy ] && NETS="$NETS,$r"; done
python3 compare.py --runs $NETS --max-k 7 --out logs/compare_s103.md >> logs/compare_s103.log 2>&1
say DONE
