#!/bin/bash
# L4 05.11: for each snapshot c1..c3 of seed103_ssl (contrastive next-event SSL, resumed 06:07 UTC): fine-tune on val
# (finetune_t4v10.py, lr 3e-5, 1 epoch, 2 seeds), then blends against the best blend (val_all 0.387782).
# log logs/sslpost.log, stop: touch logs/sslpost.STOP
cd ~/avito_claude
L=logs/sslpost.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
B="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:2"
bl() { python3 blend.py --runs "$2" >> logs/blssl_$1.log 2>&1; say "  blend $1 $(grep -o '"val_all": [0-9.]*' logs/blssl_$1.log | tail -1)"; }
say start
for c in 1 2 3; do
  while [ ! -f runs/seed103_ssl/snapshots/c$c/test_scores.npy ]; do
    [ -f logs/sslpost.STOP ] && { say STOP; exit 0; }
    pgrep -f '[o]vernight2.py --run seed103_ssl' > /dev/null || { sleep 60; [ -f runs/seed103_ssl/snapshots/c$c/test_scores.npy ] || { say "no c$c and no training"; exit 1; }; }
    sleep 60
  done
  say "snapshot c$c $(grep -h '"snapshot"' runs/seed103_ssl/train.jsonl | grep "\"cycle\": $c," | grep -o '"val_all": [0-9.]*')"
  for k in 0 1; do
    [ -f logs/sslpost.STOP ] && { say STOP; exit 0; }
    r=ftval_sslc${c}_s$k
    [ -f runs/$r/test_scores.npy ] && { say "skip $r"; continue; }
    rm -rf runs/$r
    python3 finetune_t4v10.py --src seed103_ssl/snapshots/c$c --run $r --lr 3e-5 --epochs 1 --seed $k >> logs/$r.log 2>&1
    say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
  done
  S="seed103_ssl/snapshots/c$c"; F="ftval_sslc${c}_s0:1,ftval_sslc${c}_s1:1"
  bl c${c}_raw1 "$B,$S:1"
  bl c${c}_raw2 "$B,$S:2"
  bl c${c}_ft "$B,$F"
  bl c${c}_ft2 "$B,ftval_sslc${c}_s0:2,ftval_sslc${c}_s1:2"
  bl c${c}_rep102 "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,$S:2"
  bl c${c}_rep102ft "ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,$F"
done
say DONE
