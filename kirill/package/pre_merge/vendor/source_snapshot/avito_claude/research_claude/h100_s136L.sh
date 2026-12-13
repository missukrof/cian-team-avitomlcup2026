#!/bin/bash
# 06.11 claude, ночь: рецепт seed133 (предобучение 60 000), сид 136, MLM/NCE только у историй >= 64 событий; стоп, если eval 6000 < 0.3818 (seed133 0.382003)
export MLM_MIN_LEN=64
# 06.11 17:05: предобучение 60000 шагов, сид 133, затем линия ранжирования как у seed124; компиляция слоёв;
# стоп, если eval ранжирования 6000 < 0.3800 (seed130 0.3807); затем оценка снимков
cd ~/avito_claude
L=logs/h100_seed136_preM60L64.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
NAME=seed136_preM60L64
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume --compile-layers"
PRE="--pretrain 60000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
say "start $NAME"
( $PY cl_overnight3p.py --run $NAME --seed 136 $COMMON $PRE $RANK >> logs/$NAME.log 2>&1; say "exit $NAME rc=$?" ) &
sleep 120
bash snap_eval2.sh $NAME m36 1 2 3 >> $L 2>&1 &
until grep -q '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl 2>/dev/null; do
  sleep 60; pgrep -f "[c]l_overnight3p.py --run $NAME " > /dev/null || { say "$NAME not running"; exit 0; }
done
v=$(grep -h '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
if python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3818 else 1)"; then say "keep $NAME at 6000: $v"; else say "prune $NAME at 6000: $v"; pkill -f "[c]l_overnight3p.py --run $NAME "; touch logs/snap_m36.STOP; fi
wait
say DONE
