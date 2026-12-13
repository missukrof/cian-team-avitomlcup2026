#!/bin/bash
# fine-tune SSL snapshots c2, c3 with lr 1e-5 (SSL c1: 1e-5 beat 3e-5), two seeds each
cd ~/avito_claude
say() { echo "$(date -u +%H:%M:%S) $*" >> logs/ssl_lo.log; }
say start
for c in 2 3; do
  while [ ! -f runs/seed103_ssl/snapshots/c$c/test_scores.npy ]; do
    [ -f logs/ssl_lo.STOP ] && { say STOP; exit 0; }
    sleep 60
  done
  for k in 0 1; do
    [ -f logs/ssl_lo.STOP ] && { say STOP; exit 0; }
    r=ftval_sslc${c}_lo_s$k
    [ -f runs/$r/test_scores.npy ] && { say skip $r; continue; }
    python3 finetune_t4v10.py --src seed103_ssl/snapshots/c$c --run $r --lr 1e-5 --epochs 1 --seed $k >> logs/$r.log 2>&1
    say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
  done
done
say DONE
