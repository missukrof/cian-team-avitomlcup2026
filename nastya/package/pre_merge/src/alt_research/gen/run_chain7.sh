#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}; T=interface/train_dom.parquet
while ! grep -q "CHAIN6 DONE" runs/chain6.log 2>/dev/null; do sleep 30; done
arm() { n=$1; shift; echo "=== ARM $n $(date +%T)" >> runs/chain7.log; $PY gen/gfm6.py --mode rank --file-stride 16 --epochs 5 --no-test --out runs/$n --data $D "$@" > runs/$n.out 2>&1; grep -E '^== epoch|^FINAL|^random-order|^training pool|^feeds|^adapter|^params|^load|Error' runs/$n.out | cut -c1-200 >> runs/chain7.log; $PY -I gen/eval_rank.py runs/$n --data $D --iface interface >> runs/chain7.log 2>&1; }
DOMFT="--load runs/a0_scratch/ckpt.pt --rand-p $T --rand-col pc --read-min-p 0.5 --file-stride 1 --no-dom-token --val-dom 0 --order-w 0 --epochs 1"
arm la1_lora_dom $DOMFT --lora 8 --ft-head --lr 1e-3
arm la2_full_dom $DOMFT --lr 1e-4
echo "=== FT la3_val_on_la1 $(date +%T)" >> runs/chain7.log
$PY gen/gfm6.py --mode ft --no-test --load runs/la1_lora_dom/ckpt.pt --lora 8 --ft-head --ft-lr 1e-3 --ft-epochs 3 --val-dom 0 --out runs/la3_val_on_la1 --data $D > runs/la3_val_on_la1.out 2>&1; grep -E '^before|^OOF|^load|Error' runs/la3_val_on_la1.out | cut -c1-200 >> runs/chain7.log
$PY -I gen/eval_rank.py runs/la3_val_on_la1 --data $D --iface interface >> runs/chain7.log 2>&1
arm big1_d384 --d 384 --layers 6 --heads 8 --blocks 3 --lr 6e-4 --rand-p $T --rand-col p
echo "CHAIN7 DONE $(date +%T)" >> runs/chain7.log
