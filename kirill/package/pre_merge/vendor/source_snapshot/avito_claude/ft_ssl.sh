#!/bin/bash
# 06.11: дообучение seed117 c3 на val с SSL по историям test (sslt) и без маски (nm) против обычного (ftval_m17c3_lo_s*)
cd ~/avito_claude
L=logs/ft_ssl.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
SRC=seed117_pre1_nce3/snapshots/c3
for k in 0 1; do
  for v in sslt nm; do
    r=ftval_m17c3_${v}_s$k
    case $v in sslt) A="--ssl-w 1 --ssl-test-every 4";; nm) A="--no-mask";; esac
    [ -f runs/$r/test_scores.npy ] || /opt/conda/bin/python finetune_t4v10s.py --src $SRC --run $r --lr 1e-5 --epochs 1 --seed $k $A >> logs/$r.log 2>&1
    say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
  done
done
say DONE
