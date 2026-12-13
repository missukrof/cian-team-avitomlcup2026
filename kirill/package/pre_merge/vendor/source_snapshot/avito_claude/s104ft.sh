#!/bin/bash
# L4 05.11 night: wait for the seed104_lag line (3 cycles), fine-tune c3 then c2 on val (2 seeds each),
# weighted blends against the best blend (val_all 0.387782). log logs/s104ft.log, stop: touch logs/s104ft.STOP (between steps)
cd ~/avito_claude
L=logs/s104ft.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
say "wait seed104_lag"
while pgrep -f '[o]vernight_t4.py --run seed104_lag' > /dev/null; do sleep 60; done
say "seed104_lag finished: $(grep -h '"snapshot"' runs/seed104_lag/train.jsonl | cut -c1-90 | tr '\n' ' ')"
for c in 3 2; do
  [ -f runs/seed104_lag/snapshots/c$c/model.pt ] || { say "no c$c"; continue; }
  for k in 0 1; do
    [ -f logs/s104ft.STOP ] && { say STOP; exit 0; }
    [ -f runs/ftval_s104c${c}_s$k/test_scores.npy ] && { say "skip ftval_s104c${c}_s$k"; continue; }
    python3 finetune_t4.py --src seed104_lag/snapshots/c$c --run ftval_s104c${c}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_s104c${c}_s$k.log 2>&1
    say "finetune ftval_s104c${c}_s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_s104c${c}_s$k.log | tail -1)"
  done
done
B="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:2"
bl() { say "blend $1"; python3 blend.py --runs "$2" >> logs/bl104_$1.log 2>&1; say "  $1 $(grep -o '"val_all": [0-9.]*' logs/bl104_$1.log | head -1)"; }
bl base "$B"
for c in 3 2; do
  [ -f runs/ftval_s104c${c}_s1/test_scores.npy ] || continue
  bl ft${c}x1 "$B,ftval_s104c${c}_s0:1,ftval_s104c${c}_s1:1"
  bl ft${c}x05 "$B,ftval_s104c${c}_s0:0.5,ftval_s104c${c}_s1:0.5"
  bl ft${c}rep "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_s104c${c}_s0:1,ftval_s104c${c}_s1:1,seed102_lag/snapshots/c3:2"
done
[ -f runs/seed104_lag/snapshots/c3/test_scores.npy ] && { bl raw3x1 "$B,seed104_lag/snapshots/c3:1"; bl raw3rep "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:1,seed104_lag/snapshots/c3:1"; }
say DONE
