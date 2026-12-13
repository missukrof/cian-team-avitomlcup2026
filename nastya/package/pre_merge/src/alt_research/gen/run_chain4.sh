#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
while ! grep -q "CHAIN3 DONE" runs/chain3.log 2>/dev/null; do sleep 30; done
arm() { n=$1; shift; echo "=== ARM $n $(date +%T)" >> runs/chain4.log; $PY gen/gfm3.py --mode rank --file-stride 16 --epochs 5 --no-test --out runs/$n --data $D "$@" > runs/$n.out 2>&1; grep -E '^== epoch|^FINAL|^random-order|Error' runs/$n.out >> runs/chain4.log; $PY -I gen/eval_rank.py runs/$n --data $D --iface interface >> runs/chain4.log 2>&1; }
arm r1_dom --rand-p interface/train_rand_p.parquet
arm pb1 --pos-bias
arm s1_seed1 --seed 1
arm r2_dom_pb_w --rand-p interface/train_rand_p.parquet --pos-bias --rand-w 3
arm d8_stride8 --file-stride 8
echo "CHAIN4 DONE $(date +%T)" >> runs/chain4.log
