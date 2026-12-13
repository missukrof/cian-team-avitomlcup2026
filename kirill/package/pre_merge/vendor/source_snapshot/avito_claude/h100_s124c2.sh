#!/bin/bash
# 06.11: seed124_preM15k с компиляцией слоёв от чекпоинта шага 16500 (повтор после ошибки импорта), затем оценка снимков
cd ~/avito_claude
L=logs/h100_s124c.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
NAME=seed124_preM15k
PY=/opt/conda/bin/python
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume"
PRE="--pretrain 15000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
say "start compiled"
( $PY fable_overnight3p.py --run $NAME --seed 124 $COMMON $PRE $RANK --compile-layers >> logs/$NAME.log 2>&1; say "exit compiled rc=$?" ) &
sleep 120
bash snap_eval2.sh $NAME m24 1 2 3 >> $L 2>&1 &
wait
say DONE
