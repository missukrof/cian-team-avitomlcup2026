#!/bin/bash
# L4 day: finish night_lag (cycle 2 from step 42000) -> fine-tune c2 on val, 2 seeds -> table and submissions -> resume seed104_old.
# bash l4_day.sh   log logs/l4_day.log, stop: touch logs/l4_day.STOP
cd ~/avito_claude
L=logs/l4_day.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
say start
if [ ! -f work/tmp/avito_claude/RESTORED ]; then
  say restore; bash restore_t4.sh >> logs/t4_restore.out 2>&1; say "restore rc=$?"
fi
[ -f work/tmp/avito_claude/RESTORED ] || { say "no RESTORED marker, exit"; exit 1; }

say "night_lag resume"
python overnight_t4.py --run night_lag --init runs/night_dcn_mlm/snapshots/c1/model.pt --resume --cycles 2 --peak 2.1e-4 --seed 41 \
  --train-stats c_stats_lag.npy --amp bf16 --local-only --workers 6 >> logs/night_lag.log 2>&1
say "night_lag rc=$?"
grep -h '"snapshot"' runs/night_lag/train.jsonl >> $L
[ -f runs/night_lag/snapshots/c2/test_scores.npy ] || { say "no c2 snapshot, exit"; exit 1; }

NETS="ftval_t4c4_s0,ftval_t4c4_s1,ftval_mainc3_lr3_e1_s1,seed102_lag/snapshots/c3,night_lag/snapshots/c2"
for k in 0 1; do
  [ -f logs/l4_day.STOP ] && { say STOP; exit 0; }
  say "finetune lagc2 seed $k"
  python finetune4.py --src night_lag/snapshots/c2 --run ftval_lagc2_s$k --lr 3e-5 --epochs 1 --seed $k --train-stats c_stats_lag.npy >> logs/ftval_lagc2_s$k.log 2>&1
  say "finetune seed $k rc=$?"
  [ -f runs/ftval_lagc2_s$k/test_scores.npy ] && NETS="$NETS,ftval_lagc2_s$k"
  python compare.py --runs $NETS --max-k 4 --out logs/compare_l4day.md >> logs/compare_l4day.log 2>&1
  say "compare rc=$?"
done
if [ -f runs/ftval_lagc2_s1/test_scores.npy ]; then
  python blend.py --runs ftval_lagc2_s0:1,ftval_lagc2_s1:1,seed102_lag/snapshots/c3:1 --extra ext/codex_v11.parquet:1 --out l4_lagc2x2_s102c3_nn075_v11_025 >> $L 2>&1
  python blend.py --runs ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:2 --extra ext/codex_v11.parquet:2 --out l4_lagc2x2_c4x2_s102c3_nn075_v11_025 >> $L 2>&1
  say "blends rc=$?"
fi

[ -f logs/l4_day.STOP ] && { say STOP; exit 0; }
say "seed104_old resume"
python overnight_t4.py --run seed104_old --resume --cycles 3 --peak 3e-4 --seed 104 --amp bf16 --local-only --workers 6 >> logs/seed104_old.log 2>&1
say "seed104_old rc=$?"
say DONE
