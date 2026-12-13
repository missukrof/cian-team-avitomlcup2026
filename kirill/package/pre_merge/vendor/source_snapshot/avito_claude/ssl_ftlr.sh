#!/bin/bash
cd ~/avito_claude
say() { echo "$(date -u +%H:%M:%S) $*" >> logs/ssl_ftlr.log; }
say start
for lr in 1e-5 5e-5; do
  r=ftval_sslc1_lr${lr}_s0
  [ -f runs/$r/test_scores.npy ] && { say skip $r; continue; }
  python3 finetune_t4v10.py --src seed103_ssl/snapshots/c1 --run $r --lr $lr --epochs 1 --seed 0 >> logs/$r.log 2>&1
  say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
done
say DONE
