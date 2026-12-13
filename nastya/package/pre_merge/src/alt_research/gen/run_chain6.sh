#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}; T=interface/train_dom.parquet
while ! grep -q "CHAIN5 DONE" runs/chain5.log 2>/dev/null; do sleep 30; done
arm() { n=$1; shift; echo "=== ARM $n $(date +%T)" >> runs/chain6.log; $PY gen/gfm5.py --mode rank --file-stride 16 --epochs 5 --no-test --out runs/$n --data $D "$@" > runs/$n.out 2>&1; grep -E '^== epoch|^FINAL|^random-order|^training pool|^feeds|Error' runs/$n.out >> runs/chain6.log; $PY -I gen/eval_rank.py runs/$n --data $D --iface interface >> runs/chain6.log 2>&1; }
arm ab1_token_only --rand-p $T --rand-col p --no-order-gate
arm ab2_gate_only --rand-p $T --rand-col p --no-dom-token
arm r8_dom_stride8 --rand-p $T --rand-col p --file-stride 8
echo "CHAIN6 DONE $(date +%T)" >> runs/chain6.log
