#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25 || exit 1
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
C="--mode rank --data $D --file-stride 16 --epochs 5 --no-test"
run() { name=$1; shift; echo "=== ARM $name $(date -u +%H:%M:%S)"; $PY -I -u gen/gfm.py --out runs/$name $C "$@" 2>&1 | grep -v '^step\|^args' || echo "ARM $name FAILED"
        $PY -I gen/eval_rank.py runs/$name --data $D --iface interface > runs/$name/eval.txt 2>&1; cat runs/$name/eval.txt; }
run a0_scratch
run a1_pre  --init runs/s200/ckpt.pt --lr-backbone 3e-4 --gen-aux 0.3
run a2_pre_gf --init runs/s200/ckpt.pt --lr-backbone 3e-4 --gen-aux 0.3 --gen-feats
run a3_big_pre_gf --init runs/b200/ckpt.pt --lr-backbone 2e-4 --gen-aux 0.3 --gen-feats --d 384 --layers 6 --heads 8 --width 1536 --lr 6e-4
run a4_big_scratch --d 384 --layers 6 --heads 8 --width 1536 --lr 6e-4
echo "ARMS DONE $(date -u +%H:%M:%S)"
