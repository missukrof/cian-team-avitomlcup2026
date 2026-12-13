#!/bin/bash
# 06.11: дообучение без маски для SSL-членов лучшего бленда (seed108 c2, seed103 c3, seed103 c4), зерна 0, 1
cd ~/avito_claude
L=logs/ft_nm.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
for spec in n3ac2:seed108_ssl_nce3/snapshots/c2 sslc3:seed103_ssl/snapshots/c3 s103c4:seed103_ssl/snapshots/c4; do
  tag=${spec%%:*}; src=${spec#*:}
  for k in 0 1; do
    r=ftval_${tag}_nm_s$k
    [ -f runs/$r/test_scores.npy ] || /opt/conda/bin/python finetune_t4v10s.py --src $src --run $r --lr 1e-5 --epochs 1 --seed $k --no-mask >> logs/$r.log 2>&1
    say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1) lo: $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_${tag}_lo_s$k.log 2>/dev/null | tail -1)"
  done
done
say DONE
