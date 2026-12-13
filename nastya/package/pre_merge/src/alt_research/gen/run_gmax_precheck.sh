#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}; T=interface/train_dom.parquet
ev() { $PY -I gen/eval_rank.py runs/$1 --data $D --iface interface >> runs/gmax.log 2>&1; }
echo "=== 1 pretrain (label-free, domain-aware exposure) $(date +%T)" >> runs/gmax.log
$PY gen/gfm7.py --mode pretrain --file-stride 16 --epochs 3 --batch 96 --lr 6e-4 --rand-p $T --rand-col pc --out runs/g_pre --data $D > runs/g_pre.out 2>&1
echo "=== 2 zero-shot read of the pretrained model $(date +%T)" >> runs/gmax.log
$PY gen/gfm7.py --mode ratio --init runs/g_pre/ckpt.pt --epochs 0 --file-stride 64 --no-test --rand-p $T --rand-col pc --out runs/g_zero --data $D 2>&1 | grep -E '^FINAL|Error' >> runs/gmax.log
echo "=== 3 generative ranker: pretrained + listwise labels $(date +%T)" >> runs/gmax.log
$PY gen/gfm7.py --mode ratio --init runs/g_pre/ckpt.pt --epochs 4 --lr 3e-4 --file-stride 16 --no-test --rand-p $T --rand-col pc --out runs/g_ratio --data $D > runs/g_ratio.out 2>&1; grep -E '^== epoch|^FINAL|Error' runs/g_ratio.out >> runs/gmax.log; ev g_ratio
echo "=== 4 control: the same generative ranker without pretraining $(date +%T)" >> runs/gmax.log
$PY gen/gfm7.py --mode ratio --epochs 4 --lr 6e-4 --file-stride 16 --no-test --rand-p $T --rand-col pc --out runs/g_ratio0 --data $D > runs/g_ratio0.out 2>&1; grep -E '^== epoch|^FINAL|Error' runs/g_ratio0.out >> runs/gmax.log; ev g_ratio0
echo "=== 5 with the generative loss kept during label training $(date +%T)" >> runs/gmax.log
$PY gen/gfm7.py --mode ratio --init runs/g_pre/ckpt.pt --epochs 4 --lr 3e-4 --gen-aux 0.2 --file-stride 16 --no-test --rand-p $T --rand-col pc --out runs/g_ratio_aux --data $D > runs/g_ratio_aux.out 2>&1; grep -E '^== epoch|^FINAL|Error' runs/g_ratio_aux.out >> runs/gmax.log; ev g_ratio_aux
echo "GMAX PRECHECK DONE $(date +%T)" >> runs/gmax.log
