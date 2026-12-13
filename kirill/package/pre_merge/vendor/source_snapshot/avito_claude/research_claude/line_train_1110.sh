#!/bin/bash
# 10.11 claude: только обучение линии set-MLM из research_claude/big_line_cmlm.sh (та же команда и та же отсечка 0.3810 на eval 6000),
# без snap_eval2 (пробные дообучения снимков в смеси не идут) и без хвоста; хвост (fut2full, hm_, смеси) - отдельным скриптом line_tail_1110.sh.
# line_train_1110.sh SEED D LAYERS TAG [CMLM]; лог logs/big_<TAG>.log, прогон runs/seed<SEED>_d<D>L<LAYERS>_preM60L64_cmlm.
export MLM_MIN_LEN=64
SEED=$1; D=$2; LY=$3; TAG=$4; CMLM=${5:-1.0}
cd ~/avito_claude
NAME=seed${SEED}_d${D}L${LY}_preM60L64_cmlm
L=logs/big_$TAG.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 3 --amp bf16 --resume --compile-layers --d $D --layers $LY --heads 8"
PRE="--pretrain 60000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
say "start $NAME (line_train_1110.sh)"
(
  for t in 1 2 3 4; do
    [ -f runs/$NAME/DONE ] || [ -f runs/$NAME/PRUNED ] && break
    $PY research_claude/cmlm_overnight3p.py --run $NAME --seed $SEED $COMMON $PRE $RANK --cmlm $CMLM >> logs/$NAME.log 2>&1; say "exit $NAME try $t rc=$?"
    sleep 30
  done
) &
TRAIN=$!
until grep -q '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl 2>/dev/null; do
  sleep 60; kill -0 $TRAIN 2>/dev/null || { say "$NAME training loop ended before eval 6000"; exit 1; }
done
v=$(grep -h '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
if python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3810 else 1)"; then say "keep $NAME at 6000: $v"; else say "prune $NAME at 6000: $v"; touch runs/$NAME/PRUNED; pkill -f "[c]mlm_overnight3p.py --run $NAME "; exit 0; fi
wait $TRAIN
[ -f runs/$NAME/snapshots/c3/test_scores.npy ] && say "c3 ready" || say "no c3"
