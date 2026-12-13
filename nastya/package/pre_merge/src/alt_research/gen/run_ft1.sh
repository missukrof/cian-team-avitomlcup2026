#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
run() { n=$1; shift; echo "=== FT $n $(date +%T)" >> runs/ft.log; $PY gen/gfm3.py --mode ft --no-test --load runs/a0_scratch/ckpt.pt --out runs/$n --data $D "$@" > runs/$n.out 2>&1; grep -E '^before|^fold|^OOF|Error' runs/$n.out >> runs/ft.log; }
run ft_full_a --ft-lr 1e-4 --ft-epochs 2
run ft_full_b --ft-lr 3e-4 --ft-epochs 3
run ft_lora8 --lora 8 --ft-head --ft-lr 1e-3 --ft-epochs 3
run ft_lora32 --lora 32 --ft-head --ft-lr 1e-3 --ft-epochs 4
echo "FT1 DONE $(date +%T)" >> runs/ft.log
