#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}; T=interface/train_dom.parquet
while ! grep -q "CHAIN4 DONE" runs/chain4.log 2>/dev/null; do sleep 30; done
arm() { n=$1; shift; echo "=== ARM $n $(date +%T)" >> runs/chain5.log; $PY gen/gfm4.py --mode rank --file-stride 16 --epochs 5 --no-test --out runs/$n --data $D "$@" > runs/$n.out 2>&1; grep -E '^== epoch|^FINAL|^random-order|^training pool|^feeds|Error' runs/$n.out >> runs/chain5.log; $PY -I gen/eval_rank.py runs/$n --data $D --iface interface >> runs/chain5.log 2>&1; }
arm i1_indomain --rand-p $T --rand-col pc --read-min-p 0.5 --file-stride 1
arm q1_pc --rand-p $T --rand-col pc
arm w1_ratio --rand-p $T --rand-col p --w-col w
arm h1_domhead --rand-p $T --rand-col p --dom-head
echo "CHAIN5 DONE $(date +%T)" >> runs/chain5.log
