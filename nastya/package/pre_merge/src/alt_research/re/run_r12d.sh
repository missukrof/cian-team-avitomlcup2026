#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
while ! grep -q "R12C DONE" runs/r12c.out 2>/dev/null; do sleep 20; done
for k in p d pd; do echo "===== layer f5$k" >> runs/r12d.out; $PY -u -I re/r12d_eval.py runs/f5layers/f5${k}_val.parquet $D interface >> runs/r12d.out 2>&1; done
echo "R12D DONE $(date +%T)" >> runs/r12d.out
