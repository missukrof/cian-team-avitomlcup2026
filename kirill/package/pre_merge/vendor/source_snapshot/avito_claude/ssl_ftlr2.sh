#!/bin/bash
cd ~/avito_claude
say() { echo "$(date -u +%H:%M:%S) $*" >> logs/ssl_ftlr.log; }
while pgrep -f '[s]sl_ftlr.sh' > /dev/null; do sleep 20; done
for spec in "5e-6 0" "1e-5 1"; do
  set -- $spec
  r=ftval_sslc1_lr$1_s$2
  [ -f runs/$r/test_scores.npy ] && { say skip $r; continue; }
  python3 finetune_t4v10.py --src seed103_ssl/snapshots/c1 --run $r --lr $1 --epochs 1 --seed $2 >> logs/$r.log 2>&1
  say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
done
say DONE2
