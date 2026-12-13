#!/bin/bash
# hist_chain.sh with the faster stats_hist_asof2.py. History-users statistics as of the feed time (stats_hist_asof.py) -> packed_h with them for train and val ->
# one more cycle of main from c3 exactly as main_t4c4 -> fine-tune on val, 2 seeds -> compare with ftval_t4c4_s0/s1.
# log logs/hist_chain.log, stop: touch logs/hist_chain.STOP
cd ~/avito_claude
L=logs/hist_chain.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
P=work/tmp/avito_claude/packed; H=work/tmp/avito_claude/packed_h
say start
if [ ! -f $P/val/c_stats_h.npy ]; then
  say stats; python3 stats_hist_asof2.py --procs 8 >> $L 2>&1; say "stats rc=$?"
fi
[ -f $P/val/c_stats_h.npy ] || { say "no stats, exit"; exit 1; }
for s in train val test; do
  mkdir -p $H/$s
  for f in $P/$s/*; do ln -sfn $f $H/$s/$(basename $f); done
done
ln -sfn $P/train/c_stats_h.npy $H/train/c_stats.npy
ln -sfn $P/val/c_stats_h.npy $H/val/c_stats.npy
ls -la $H/train/c_stats.npy $H/val/c_stats.npy $H/test/c_stats.npy >> $L
[ -f logs/hist_chain.STOP ] && { say STOP; exit 0; }
pkill -f "--run seed104_ol[d]" && say "seed104_old stopped (resumable from ckpt)"
RUN=main_h4
python3 run_pack.py $H overnight_t4.py --run $RUN --init runs/night_dcn_mlm/snapshots/c3/model.pt --resume --cycles 1 --peak 1.03e-4 --seed 47 \
  --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
say "train rc=$?"
grep -h '"snapshot"' runs/$RUN/train.jsonl >> $L
[ -f runs/$RUN/snapshots/c1/test_scores.npy ] || { say "no snapshot, exit"; exit 1; }
NETS="ftval_t4c4_s0,ftval_t4c4_s1,seed102_lag/snapshots/c3,ftval_lagc2_s1"
for k in 0 1; do
  [ -f logs/hist_chain.STOP ] && { say STOP; exit 0; }
  python3 run_pack.py $H finetune_t4.py --src $RUN/snapshots/c1 --run ftval_h4_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_h4_s$k.log 2>&1
  say "finetune $k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_h4_s$k.log | tail -1)"
  [ -f runs/ftval_h4_s$k/test_scores.npy ] && NETS="$NETS,ftval_h4_s$k"
  python3 compare.py --runs $NETS --max-k 4 --out logs/compare_h4.md >> logs/compare_h4.log 2>&1
done
say DONE
