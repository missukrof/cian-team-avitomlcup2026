#!/bin/bash
# Position bias by feed length in train (Fable review, item 3): overnight_t4l.py adds a zero-initialised (length bucket x position<64)
# bias to the train logits. Adaptation 6000 steps from main_t4c4 c1 as adapt6k_o, fine-tune on val 2 seeds, against
# ftval_adapt6k_o_s0/s1 0.38592 / 0.38563. Starts after trunc.sh in h100_post.sh. log logs/poslen.log
cd ~/avito_claude
RUN=adapt6k_pl
L=logs/poslen.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
until grep -q "trunc done" logs/h100_post.log 2>/dev/null; do sleep 60; done
if [ ! -f runs/$RUN/snapshots/c1/model.pt ]; then
  say "train $RUN"
  python3 overnight_t4l.py --run $RUN --init runs/main_t4c4/snapshots/c1/model.pt --resume --cycles 1 --cycle-steps 6000 \
    --warmup 300 --peak 3e-5 --seed 47 --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
  say "train $RUN rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-120)"
fi
for k in 0 1; do
  [ -f runs/ftval_${RUN}_s$k/test_scores.npy ] && continue
  python3 finetune_t4.py --src $RUN/snapshots/c1 --run ftval_${RUN}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_${RUN}_s$k.log 2>&1
  say "finetune ftval_${RUN}_s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_${RUN}_s$k.log | tail -1)"
done
