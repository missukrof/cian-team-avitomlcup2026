#!/bin/bash
cd ${WORK_ROOT:-.}/alt_2026-11-25 || exit 1
PY=${PY_TORCH:-python3}; D=${AVITO_RAW:-data/competition}
while pgrep -f "out runs/a1_pre" > /dev/null; do sleep 15; done
C="--mode rank --data $D --file-stride 16 --epochs 5 --no-test"
ev() { $PY -I gen/eval_rank.py runs/$1 --data $D --iface interface > runs/$1/eval.txt 2>&1; echo "--- eval $1"; grep 'epoch\|FINAL' runs/$1/log.txt | cut -c1-90; cat runs/$1/eval.txt; }
run() { name=$1; shift; echo "=== ARM $name $(date -u +%H:%M:%S)"; $PY -I -u gen/gfm.py --out runs/$name $C "$@" > runs/$name.out 2>&1 || { echo "ARM $name FAILED"; tail -5 runs/$name.out; }; ev $name; }
ev a1_pre
run b1_init_only --init runs/s200/ckpt.pt
run a5_sid --sid 4096,4096
run a6_sid_fine --sid 1024,4096,4096 --sid-drop 0.2
for cfg in "t20 20 0.02" "t60 60 0.05"; do set -- $cfg
  $PY -I -u gen/arflow.py --out runs/ttt_$1 --data $D --train-feeds 2000 --holdout 0 --file-stride 128 --epochs 0 --load runs/b200/ckpt.pt --d 384 --layers 6 --heads 8 --width 1536 --ttt-steps $2 --ttt-lr $3 2>&1 | grep -v '^args' | tail -2
  echo "--- ttt $1"; $PY -I gen/eval_ttt.py runs/ttt_$1 $D; rm -f runs/ttt_$1/val_scores.npz
done
echo "ARMS DONE $(date -u +%H:%M:%S)"
