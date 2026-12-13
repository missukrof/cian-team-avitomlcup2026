#!/bin/bash
# 06.11: дообучение seed117 c3 с top-k ListMLE (статья Avito) без маски против softmax без маски (ftval_m17c3_nm_s*)
cd ~/avito_claude
L=logs/ft_mle.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
for k in 0 1; do
  r=ftval_m17c3_mle_s$k
  [ -f runs/$r/test_scores.npy ] || /opt/conda/bin/python finetune_t4v10s.py --src seed117_pre1_nce3/snapshots/c3 --run $r --lr 1e-5 --epochs 1 --seed $k --no-mask --loss listmle >> logs/$r.log 2>&1
  say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
done
say DONE
