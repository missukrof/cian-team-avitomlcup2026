#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25 || exit 1
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
SMALL="--d 192 --layers 4 --heads 4 --width 768 --lr 6e-4"; BIG="--d 384 --layers 6 --heads 8 --width 1536 --lr 4e-4"
for arm in "s50 50000 $SMALL" "b50 50000 $BIG" "s200 200000 $SMALL" "b200 200000 $BIG"; do
  set -- $arm; name=$1; nf=$2; shift 2
  echo "=== ARM $name $(date -u +%H:%M:%S)"
  $PY -I -u gen/arflow.py --out runs/$name --data $D --train-feeds $nf --holdout 2000 --epochs 3 "$@" || echo "ARM $name FAILED rc=$?"
  $PY -I gen/eval_gen.py runs/$name --data $D --base interface/base96_val.parquet > runs/$name/eval.txt 2>&1 || echo "EVAL $name FAILED"
  cat runs/$name/eval.txt
done
echo "GRID DONE $(date -u +%H:%M:%S)"
