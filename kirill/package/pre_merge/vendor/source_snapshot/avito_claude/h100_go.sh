#!/bin/bash
# 06.11 H100: после восстановления /tmp - seed128 (resume), seed124 длинное предобучение (resume), дообучение m17c3 без маски, зерно 1
cd ~/avito_claude
L=logs/h100_go.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say restored
setsid bash l4_s128.sh < /dev/null > /dev/null 2>&1 &
setsid bash h100_preM.sh < /dev/null > /dev/null 2>&1 &
rmdir runs/ftval_m17c3_nm_s1 2>/dev/null
r=ftval_m17c3_nm_s1
/opt/conda/bin/python finetune_t4v10s.py --src seed117_pre1_nce3/snapshots/c3 --run $r --lr 1e-5 --epochs 1 --seed 1 --no-mask >> logs/$r.log 2>&1
say "$r rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
