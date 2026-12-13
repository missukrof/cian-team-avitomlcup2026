#!/bin/bash
# T4 night for the strongest net: restore -> one more (shortened) cycle of main from c3 -> fine-tune on val, 2 seeds -> val table and submissions.
# bash t4_night.sh [DEADLINE_UTC=02:00]   log logs/t4_night.log, stop: touch logs/t4_night.STOP
cd ~/avito_claude
L=logs/t4_night.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
DEADLINE=${1:-02:00}
say "start, training ends by $DEADLINE UTC"
if [ ! -f work/tmp/avito_claude/RESTORED ]; then
  say restore; bash restore_t4.sh >> logs/t4_restore.out 2>&1; say "restore rc=$?"
fi
[ -f work/tmp/avito_claude/RESTORED ] || { say "no RESTORED marker, exit"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> $L

RUN=main_t4c4
for try in 1 2; do
  [ -f logs/t4_night.STOP ] && { say STOP; exit 0; }
  MA="--micro 64 --accum 2"; [ $try = 2 ] && MA="--micro 32 --accum 4"
  say "train try $try $MA"
  python overnight_t4.py --run $RUN --init runs/night_dcn_mlm/snapshots/c3/model.pt --resume --cycles 1 --peak 1.03e-4 --seed 47 \
    --amp fp16 --local-only --workers 6 --deadline-utc $DEADLINE $MA >> logs/$RUN.log 2>&1
  say "train rc=$?"
  [ -f runs/$RUN/snapshots/c1/test_scores.npy ] && break
  grep -q "out of memory" logs/$RUN.log || break
done
[ -f runs/$RUN/snapshots/c1/test_scores.npy ] || { say "no snapshot, exit"; exit 1; }
grep -h '"snapshot"' runs/$RUN/train.jsonl >> $L

NETS="ftval_mainc3_lr3_e1,ftval_mainc3_lr3_e1_s1,seed102_lag/snapshots/c3,$RUN/snapshots/c1"
for k in 0 1; do
  [ -f logs/t4_night.STOP ] && { say STOP; break; }
  say "finetune seed $k"
  python finetune_t4.py --src $RUN/snapshots/c1 --run ftval_t4c4_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_t4c4_s$k.log 2>&1
  say "finetune seed $k rc=$?"
  [ -f runs/ftval_t4c4_s$k/test_scores.npy ] && NETS="$NETS,ftval_t4c4_s$k"
  python compare.py --runs $NETS --max-k 4 --out logs/compare_t4.md >> logs/compare_t4.log 2>&1
  say "compare rc=$?"
done
if [ -f runs/ftval_t4c4_s1/test_scores.npy ]; then
  python blend.py --runs ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:1 --extra ext/codex_v11.parquet:1 --out t4_ftc4x2_s102c3_nn075_v11_025 >> $L 2>&1
  python blend.py --runs ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_mainc3_lr3_e1:1,ftval_mainc3_lr3_e1_s1:1,seed102_lag/snapshots/c3:2 --extra ext/codex_v11.parquet:2 --out t4_ftc4c3_s102c3_nn075_v11_025 >> $L 2>&1
elif [ -f runs/ftval_t4c4_s0/test_scores.npy ]; then
  python blend.py --runs ftval_t4c4_s0:1,ftval_mainc3_lr3_e1_s1:1,seed102_lag/snapshots/c3:1 --extra ext/codex_v11.parquet:1 --out t4_ftc4_c3s1_s102c3_nn075_v11_025 >> $L 2>&1
fi
say "blends rc=$?"
say DONE
