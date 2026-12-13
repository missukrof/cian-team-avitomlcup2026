#!/bin/bash
# 10.11 claude: полная линия рецепта set-MLM с входами K3 у кандидата (таблица K3 для строк train - "только прошлое", research_fable2/k3/train_c_k3_pastb.npy).
# Копия research_claude/line_train_1110.sh: те же размеры, предобучение и отсечка 0.3810 на eval 6000; тренер research_fable2/k3_overnight3p_v2.py
# (копия cmlm2_overnight3p.py: set-MLM с маской только контента, v2) с флагами --k3 1 --k3-train. Отличия от линии 145: маска set-MLM v2 и входы K3.
# line_train_k3_1110.sh SEED D LAYERS TAG; прогон runs/seed<SEED>_d<D>L<LAYERS>_preM60L64_cmlm2_k3past, лог logs/big_<TAG>.log. Повторный запуск продолжает (--resume).
export MLM_MIN_LEN=64
SEED=$1; D=$2; LY=$3; TAG=$4
cd ~/avito_claude
NAME=seed${SEED}_d${D}L${LY}_preM60L64_cmlm2_k3past
L=logs/big_$TAG.log; K=research_fable2/k3; TR=research_fable2/k3_overnight3p_v2.py
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
[ -f $K/train_c_k3_pastb.npy ] || { say "no $K/train_c_k3_pastb.npy"; exit 1; }
cat $K/train_c_k3_pastb.npy $K/val_c_k3.npy $K/test_c_k3.npy > /dev/null
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 3 --amp bf16 --resume --compile-layers --d $D --layers $LY --heads 8"
PRE="--pretrain 60000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
say "start $NAME (line_train_k3_1110.sh)"
(
  for t in 1 2 3 4; do
    [ -f runs/$NAME/DONE ] || [ -f runs/$NAME/PRUNED ] && break
    $PY $TR --run $NAME --seed $SEED $COMMON $PRE $RANK --cmlm 1.0 --k3 1 --k3-train train_c_k3_pastb.npy >> logs/$NAME.log 2>&1; say "exit $NAME try $t rc=$?"
    sleep 30
  done
) &
TRAIN=$!
until grep -q '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl 2>/dev/null; do
  sleep 60; kill -0 $TRAIN 2>/dev/null || { say "$NAME training loop ended before eval 6000"; exit 1; }
done
v=$(grep -h '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
if python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3810 else 1)"; then say "keep $NAME at 6000: $v"; else say "prune $NAME at 6000: $v"; touch runs/$NAME/PRUNED; pkill -f "[k]3_overnight3p_v2.py --run $NAME "; exit 0; fi
wait $TRAIN
[ -f runs/$NAME/snapshots/c3/test_scores.npy ] && say "c3 ready" || say "no c3"
