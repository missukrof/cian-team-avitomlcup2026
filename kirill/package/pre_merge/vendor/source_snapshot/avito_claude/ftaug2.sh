#!/bin/bash
# L4 05.11: after ftaug.sh - augmentation with constant lr and cosine from a doubled peak (main_t4c4 c1).
# log logs/ftaug.log (shared), stop: touch logs/ftaug.STOP
cd ~/avito_claude
L=logs/ftaug.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
while pgrep -f '[f]taug.sh' > /dev/null; do sleep 30; done
SRC=main_t4c4/snapshots/c1
run() {
  n=$1; shift
  for k in 0 1; do
    [ -f logs/ftaug.STOP ] && { say STOP; exit 0; }
    r=fta_${n}_s$k
    [ -f runs/$r/test_scores.npy ] && { say "skip $r"; continue; }
    rm -f logs/$r.log
    python3 finetune_t4a.py --src $SRC --run $r --seed $k "$@" >> logs/$r.log 2>&1
    say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
  done
}
say "start ftaug2"
run c1aug --lr 3e-5 --epochs 1 --aug-cand 0.5 --aug-hist 0.5
run c2aug --lr 3e-5 --epochs 2 --aug-cand 0.5 --aug-hist 0.5
run cos2aug6 --lr 6e-5 --epochs 2 --sched cos --aug-cand 0.5 --aug-hist 0.5
say DONE2
