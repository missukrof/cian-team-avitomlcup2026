#!/bin/bash
# L4 05.11: multi-epoch fine-tuning on val with augmentation and cosine lr (finetune_t4a.py) on main_t4c4 c1,
# against ftval_t4c4_s0/s1 (1 epoch, const lr: 0.38625 / 0.38646). log logs/ftaug.log, stop: touch logs/ftaug.STOP
cd ~/avito_claude
L=logs/ftaug.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
SRC=main_t4c4/snapshots/c1
run() {  # name, args
  n=$1; shift
  for k in 0 1; do
    [ -f logs/ftaug.STOP ] && { say STOP; exit 0; }
    r=fta_${n}_s$k
    [ -f runs/$r/test_scores.npy ] && { say "skip $r"; continue; }
    rm -f logs/$r.log
    python3 finetune_t4a.py --src $SRC --run $r --lr 3e-5 --seed $k "$@" >> logs/$r.log 2>&1
    say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
  done
}
say "start"
run cos1 --epochs 1 --sched cos
run cos2 --epochs 2 --sched cos
run cos2aug --epochs 2 --sched cos --aug-cand 0.5 --aug-hist 0.5
run cos3aug --epochs 3 --sched cos --aug-cand 0.5 --aug-hist 0.5
run cos2augc --epochs 2 --sched cos --aug-cand 0.5
say DONE
