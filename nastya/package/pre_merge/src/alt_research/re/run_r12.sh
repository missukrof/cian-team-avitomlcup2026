#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
while pgrep -f r12b_domain_worlds > /dev/null; do sleep 15; done
mkdir -p runs/f5layers
$PY -u -I re/r12c_train.py $D runs/f5d_rows.parquet runs/f5layers > runs/r12c.out 2>&1
echo "R12C DONE $(date +%T)" >> runs/r12c.out
