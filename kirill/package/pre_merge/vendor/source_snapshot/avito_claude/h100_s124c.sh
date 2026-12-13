#!/bin/bash
# 06.11: seed124_preM15k перезапуск с компиляцией слоёв (fable_overnight3p.py --compile-layers) от свежего чекпоинта, затем оценка снимков
cd ~/avito_claude
L=logs/h100_s124c.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
NAME=seed124_preM15k
PY=/opt/conda/bin/python
t0=$(stat -c %Y runs/$NAME/ckpt.pt)
say "wait new ckpt (current $(date -u -d @$t0 +%H:%M:%S))"
while [ "$(stat -c %Y runs/$NAME/ckpt.pt)" = "$t0" ]; do sleep 10; done
sleep 20
say "new ckpt; stop eager run"
pkill -f "[f]able_overnight3.py --run $NAME "
while pgrep -f "[f]able_overnight3.py --run $NAME " > /dev/null; do sleep 5; done
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume"
PRE="--pretrain 15000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
say "start compiled"
( $PY fable_overnight3p.py --run $NAME --seed 124 $COMMON $PRE $RANK --compile-layers >> logs/$NAME.log 2>&1; say "exit compiled rc=$?" ) &
sleep 120
bash snap_eval2.sh $NAME m24 1 2 3 >> $L 2>&1 &
wait
say DONE
