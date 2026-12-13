#!/bin/bash
# One more SGDR cycle of seed102_lag (c3 was +0.002 over c2, curve not flat) after hist_fast.sh: copy of the run, resume to 4 cycles
# (cycle-4 peak 3e-4 * 0.7^3), warm page cache for lag stats first; then fine-tune c4 on val (2 seeds) and compare with the best.
# log logs/s102c4.log, stop: touch logs/s102c4.STOP
cd ~/avito_claude
L=logs/s102c4.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
until grep -q DONE logs/hist_fast.log; do sleep 30; done
[ -f logs/s102c4.STOP ] && { say STOP; exit 0; }
RUN=seed102_lag4
if [ ! -d runs/$RUN ]; then
  mkdir -p runs/$RUN && cp runs/seed102_lag/ckpt.pt runs/seed102_lag/config.json runs/seed102_lag/train.jsonl runs/$RUN/ && cp -r runs/seed102_lag/snapshots runs/$RUN/
fi
t=$(date +%s); for f in $(ls -S work/tmp/avito_claude/packed/train/*.npy | grep -vE '/c_stats(_h)?\.npy$'); do cat $f > /dev/null; done; say "warm $(( $(date +%s) - t ))s"
say "train $RUN"
python3 overnight_t4.py --run $RUN --resume --cycles 4 --seed 102 --train-stats c_stats_lag.npy --amp bf16 --local-only --workers 6 >> logs/$RUN.log 2>&1
say "train rc=$? $(grep -h '"snapshot", "cycle": 4' runs/$RUN/train.jsonl | cut -c1-200)"
[ -f runs/$RUN/snapshots/c4/test_scores.npy ] || { say "no c4, exit"; exit 1; }
NETS="ftval_lagc2_s0,ftval_lagc2_s1,ftval_t4c4_s0,ftval_t4c4_s1,seed102_lag/snapshots/c3,$RUN/snapshots/c4"
for k in 0 1; do
  [ -f logs/s102c4.STOP ] && { say STOP; exit 0; }
  python3 finetune4.py --src $RUN/snapshots/c4 --run ftval_s102c4_s$k --lr 3e-5 --epochs 1 --seed $k --train-stats c_stats_lag.npy >> logs/ftval_s102c4_s$k.log 2>&1
  say "finetune s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_s102c4_s$k.log | tail -1)"
  [ -f runs/ftval_s102c4_s$k/test_scores.npy ] && NETS="$NETS,ftval_s102c4_s$k"
done
python3 compare.py --runs $NETS --max-k 5 --out logs/compare_s102c4.md >> logs/compare_s102c4.log 2>&1
say DONE
