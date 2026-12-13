#!/bin/bash
# Top-3 history similarity over distinct items (Codex 04.11: repeats of one item fill the top 3): adaptation 6000 steps from main_t4c4 c1 as adapt6k_o
# (overnight_t4u.py), fine-tune 2 seeds (finetune_t4u.py), against ftval_adapt6k_o_s0/s1 0.38592/0.38563. Runs after idb.sh.
# log logs/top3u.log, stop: touch logs/top3u.STOP
cd ~/avito_claude
L=logs/top3u.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
until grep -q DONE logs/idb.log 2>/dev/null; do [ -f logs/top3u.STOP ] && { say STOP; exit 0; }; sleep 60; done
RUN=adapt6k_u
say "train $RUN"
python3 overnight_t4u.py --run $RUN --init runs/main_t4c4/snapshots/c1/model.pt --resume --cycles 1 --cycle-steps 6000 --warmup 300 --peak 3e-5 --seed 47 \
  --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
say "train $RUN rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-200)"
for k in 0 1; do
  [ -f logs/top3u.STOP ] && { say STOP; exit 0; }
  python3 finetune_t4u.py --src $RUN/snapshots/c1 --run ftval_${RUN}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_${RUN}_s$k.log 2>&1
  say "finetune $RUN s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_${RUN}_s$k.log | tail -1)"
done
say DONE
