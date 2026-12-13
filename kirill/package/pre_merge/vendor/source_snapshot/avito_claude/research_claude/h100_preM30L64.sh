#!/bin/bash
# 06.11 claude: рецепт seed130, MLM/NCE только у историй >= 64 событий (MLM_MIN_LEN=64); стоп, если eval 6000 < 0.3810 (seed130 0.380747, seed132 0.380618)
export MLM_MIN_LEN=64
# 06.11: вдвое более длинное предобучение (30 000 шагов маскирования истории), затем линия ранжирования как у seed124; компиляция слоёв;
# стоп, если eval ранжирования 6000 < 0.3785 (seed124 0.3792); затем оценка снимков
cd ~/avito_claude
L=logs/h100_preM30L64.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
NAME=seed134_preM30L64
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume --compile-layers"
PRE="--pretrain 30000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
say "start $NAME"
( $PY cl_overnight3p.py --run $NAME --seed 134 $COMMON $PRE $RANK >> logs/$NAME.log 2>&1; say "exit $NAME rc=$?" ) &
sleep 120
bash snap_eval2.sh $NAME m34 1 2 3 >> $L 2>&1 &
until grep -q '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl 2>/dev/null; do
  sleep 60; pgrep -f "[c]l_overnight3p.py --run $NAME " > /dev/null || { say "$NAME not running"; exit 0; }
done
v=$(grep -h '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
if python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3810 else 1)"; then say "keep $NAME at 6000: $v"; else say "prune $NAME at 6000: $v"; pkill -f "[c]l_overnight3p.py --run $NAME "; touch logs/snap_m34.STOP; fi
wait
say DONE
