#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}; T=interface/train_dom.parquet; L=runs/gpu_chain.log
free_gpu() { n=0; while [ $n -lt 10 ]; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); if [ "$u" -lt 2000 ]; then n=$((n+1)); else n=0; fi; sleep 60; done; }
echo "waiting for a free GPU since $(date -u +%F\ %T)" >> $L; free_gpu; echo "GPU free, start $(date -u +%F\ %T)" >> $L
bash gen/run_gmax_precheck.sh; echo "generative precheck finished $(date -u +%F\ %T)" >> $L
free_gpu; echo "full-train ranker start $(date -u +%F\ %T)" >> $L
$PY gen/gfm7.py --mode rank --file-stride 1 --epochs 5 --rand-p $T --rand-col pc --score-test --out runs/full_dom_s0 --data $D > runs/full_dom_s0.out 2>&1
grep -E '^== epoch|^FINAL|^feeds|^random-order|Error|Traceback' runs/full_dom_s0.out >> $L
$PY -I gen/eval_rank.py runs/full_dom_s0 --data $D --iface interface >> $L 2>&1
$PY -u -I gen/eval_stack.py --data $D --iface interface --layer interface/f5t2_val.parquet runs/full_dom_s0 >> $L 2>&1
echo "ALT GPU CHAIN DONE $(date -u +%F\ %T)" >> $L
