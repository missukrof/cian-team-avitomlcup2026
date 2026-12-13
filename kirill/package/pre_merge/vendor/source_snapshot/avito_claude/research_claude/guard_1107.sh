#!/bin/bash
# 07.11 claude: сторож ночи. Если процесс обучения seed137/seed138 пропал, а runs/<NAME>/DONE нет и линия не отсечена,
# перезапуск с тем же набором флагов и --resume (с последнего чекпоинта), не больше 3 раз на линию. Лог logs/guard_1107.log.
export MLM_MIN_LEN=64
cd ~/avito_claude
L=logs/guard_1107.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume --compile-layers --d 512 --layers 8 --heads 8"
PRE="--pretrain 60000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
declare -A TRIES=( [137]=0 [138]=0 )
say start
while true; do
  for s in 137 138; do
    NAME=seed${s}_d512L8_preM60L64; LOGN=logs/night_1107.log; [ $s = 138 ] && LOGN=logs/night_1107b.log
    [ -d runs/$NAME ] || continue
    [ -f runs/$NAME/DONE ] && continue
    grep -q "prune $NAME" $LOGN 2>/dev/null && continue
    pgrep -f "[c]l_overnight3p.py --run $NAME " > /dev/null && continue
    sleep 20; pgrep -f "[c]l_overnight3p.py --run $NAME " > /dev/null && continue; [ -f runs/$NAME/DONE ] && continue
    if [ ${TRIES[$s]} -ge 3 ]; then continue; fi
    TRIES[$s]=$((TRIES[$s]+1)); say "$NAME died, restart try ${TRIES[$s]}"
    ( $PY cl_overnight3p.py --run $NAME --seed $s $COMMON $PRE $RANK >> logs/$NAME.log 2>&1; say "exit $NAME rc=$?" ) &
  done
  if [ -f runs/seed137_d512L8_preM60L64/DONE ] && { [ -f runs/seed138_d512L8_preM60L64/DONE ] || grep -q "skip\|prune\|DONE" logs/night_1107b.log 2>/dev/null; }; then say "all done"; exit 0; fi
  sleep 60
done
