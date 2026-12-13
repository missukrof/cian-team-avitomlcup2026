#!/bin/bash
# fable 05.11: position bias with a relative-position term (fable_train_nn_v9l.py, AV_POSLEN=1): the train logits get
# pos_bias(pos) + pos_bias2(round(100 * pos / n_cand)), the second term zero-initialised, so the start equals the snapshot.
# Adaptation 6000 steps from main_t4c4 c1 as adapt6k_o (trunc.sh recipe), fine-tune on val 2 seeds with fable_finetune_t4l.py,
# against ftval_adapt6k_o_s0/s1 0.38592 / 0.38563 (bucketed variant adapt6k_pl: 0.38530 / 0.38561). log logs/fable_poslen2.log
cd ~/avito_claude
RUN=adapt6k_pr
L=logs/fable_poslen2.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
if [ ! -f runs/$RUN/snapshots/c1/model.pt ]; then
  say "train $RUN"
  AV_POSLEN=1 python3 fable_overnight_t4l.py --run $RUN --init runs/main_t4c4/snapshots/c1/model.pt --resume --cycles 1 --cycle-steps 6000 \
    --warmup 300 --peak 3e-5 --seed 47 --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
  say "train $RUN rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-120)"
fi
for k in 0 1; do
  [ -f runs/ftval_${RUN}_s$k/test_scores.npy ] && continue
  AV_POSLEN=1 python3 fable_finetune_t4l.py --src $RUN/snapshots/c1 --run ftval_${RUN}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_${RUN}_s$k.log 2>&1
  say "finetune ftval_${RUN}_s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_${RUN}_s$k.log | tail -1)"
done
say DONE
