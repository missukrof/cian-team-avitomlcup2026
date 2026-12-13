#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}; T=interface/train_dom.parquet
for n in "$@"; do
  r=$($PY gen/gfm5.py --mode tholdout --emb-cpu --no-test --load runs/$n/ckpt.pt --file-offset 1 --file-stride 2 --rand-p $T --rand-col pc --read-min-p 0.5 --val-dom $( [ -f runs/$n/.dom1 ] && echo 1 || echo 0 ) --out runs/th_tmp --data $D 2>&1 | grep -E 'TRAIN-HOLDOUT|Error')
  echo "$n :: $r" >> runs/th.log
done
rm -rf runs/th_tmp; echo "TH DONE $(date +%T)" >> runs/th.log
