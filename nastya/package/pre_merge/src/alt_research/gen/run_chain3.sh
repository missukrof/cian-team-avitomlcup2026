#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25 || exit 1
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
until grep -q "ARMS DONE" runs/arms.log; do sleep 30; done
ev() { $PY -I gen/eval_rank.py runs/$1 --data $D --iface interface > runs/$1/eval.txt 2>&1; echo "--- eval $1"; grep 'epoch\|FINAL' runs/$1/log.txt | cut -c1-90; cat runs/$1/eval.txt; }
echo "=== PRETRAIN p_sid $(date -u +%H:%M:%S)"
$PY -I -u gen/gfm2.py --mode pretrain --out runs/p_sid --data $D --file-stride 16 --epochs 3 --batch 96 --lr 6e-4 --sid 4096,4096 --pre-head both > runs/p_sid.out 2>&1 || { echo "p_sid FAILED"; tail -5 runs/p_sid.out; }
grep 'ZERO-SHOT\|trained\|semantic' runs/p_sid/log.txt | cut -c1-160; grep '^step' runs/p_sid/log.txt | tail -1 | cut -c1-200
C="--mode rank --data $D --file-stride 16 --epochs 5 --no-test"
run() { name=$1; shift; echo "=== ARM $name $(date -u +%H:%M:%S)"; $PY -I -u gen/gfm2.py --out runs/$name $C "$@" > runs/$name.out 2>&1 || { echo "ARM $name FAILED"; tail -5 runs/$name.out; }; ev $name; }
run c1_sidpre_init --sid 4096,4096 --init runs/p_sid/ckpt.pt
run c2_sidpre_aux --sid 4096,4096 --init runs/p_sid/ckpt.pt --gen-aux 0.1 --pre-head sid
echo "CHAIN3 DONE $(date -u +%H:%M:%S)"
