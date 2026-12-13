#!/bin/bash
# Learned item_id embeddings (idvocab.py, 4M ids, train count >= 34) as a short adaptation from main_t4c4 c1, the adapt6k recipe,
# against the control adapt6k_o (0.38592 / 0.38563 after fine-tuning on val). Two variants one after another on the single GPU (L4/T4):
#  d:  candidates and history, 30% of candidate ids dropped in training;  dh: history only.
# Then fine-tune on val (2 seeds). log logs/idq.log, stop: touch logs/idq.STOP
cd ~/avito_claude
L=logs/idq.log
[ -f work/tmp/avito_claude/RESTORED ] || { echo "$(date +%H:%M:%S) restore" >> $L; bash restore_t4.sh; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
run() {  # run NAME CAND DROP
  RUN=adapt6k_$1
  export AV_ID_CAND=$2 AV_ID_DROP=$3
  if [ ! -f runs/$RUN/snapshots/c1/model.pt ]; then
  say "train $RUN cand=$2 drop=$3"
  python3 overnight_t4d.py --run $RUN --init runs/main_t4c4/snapshots/c1/model.pt --resume --cycles 1 --cycle-steps 6000 --warmup 300 \
    --peak 3e-5 --id-lr-mult 100 --seed 47 --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
  say "train $RUN rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-120)"
  fi
  export AV_ID_DROP=0
  for k in 0 1; do
    [ -f logs/idq.STOP ] && break
    [ -f runs/ftval_${RUN}_s$k/test_scores.npy ] && continue
    python3 finetune_t4d.py --src $RUN/snapshots/c1 --run ftval_${RUN}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_${RUN}_s$k.log 2>&1
    say "finetune ftval_${RUN}_s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_${RUN}_s$k.log | tail -1)"
  done
}
run d 1 0.3
run dh 0 0

say DONE
