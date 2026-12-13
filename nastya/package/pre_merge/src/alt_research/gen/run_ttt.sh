#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25 || exit 1
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
until grep -q "ARMS DONE" runs/arms.log; do sleep 30; done
for cfg in "t20 20 0.02" "t60 60 0.05"; do set -- $cfg
  $PY -I -u gen/arflow.py --out runs/ttt_$1 --data $D --train-feeds 2000 --holdout 0 --file-stride 128 --epochs 0 --load runs/b200/ckpt.pt --d 384 --layers 6 --heads 8 --width 1536 --ttt-steps $2 --ttt-lr $3 2>&1 | grep -v '^args' | tail -3
  echo "--- $1"; $PY -I gen/eval_ttt.py runs/ttt_$1 $D; rm -f runs/ttt_$1/val_scores.npz
done
echo "TTT DONE"
