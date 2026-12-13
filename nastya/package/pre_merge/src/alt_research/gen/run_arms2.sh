#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25 || exit 1
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
until grep -q "TTT DONE" runs/ttt.log; do sleep 30; done
C="--mode rank --data $D --file-stride 16 --epochs 5 --no-test"
run() { name=$1; shift; echo "=== ARM $name $(date -u +%H:%M:%S)"; $PY -I -u gen/gfm.py --out runs/$name $C "$@" > runs/$name.out 2>&1 || echo "ARM $name FAILED"; grep -v '^step\|^args' runs/$name.out | tail -12
        $PY -I gen/eval_rank.py runs/$name --data $D --iface interface > runs/$name/eval.txt 2>&1; cat runs/$name/eval.txt; }
run a5_sid --sid 4096,4096
run a6_sid_fine --sid 1024,4096,4096 --sid-drop 0.2
echo "ARMS2 DONE $(date -u +%H:%M:%S)"
