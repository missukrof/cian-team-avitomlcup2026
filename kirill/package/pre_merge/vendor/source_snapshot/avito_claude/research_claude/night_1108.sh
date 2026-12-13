#!/bin/bash
# 07.11 claude, ночь на H100: рецепт seed136 (предобучение 60 000, MLM/NCE у историй >= 64 событий) на модели d512 x 8 слоёв, сид 139 (третий сид).
# Отсечка задана заранее: стоп, если eval 6000 < 0.3805. Дальше: дообучения снимков на val (snap_eval2, тег m39), признаки будущего
# fut2full для c3 по 6 сидам, hm_ и смеси на рецепте public 0.39409. Правило замены: >= +0.001 val_all и не ниже на обеих половинах.
export MLM_MIN_LEN=64
cd ~/avito_claude
L=logs/night_1108.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
NAME=seed139_d512L8_preM60L64
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done; until grep -q DONE logs/n7b_blends.log 2>/dev/null; do sleep 30; done
say "restored, start $NAME"
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume --compile-layers --d 512 --layers 8 --heads 8"
PRE="--pretrain 60000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
( $PY cl_overnight3p.py --run $NAME --seed 139 $COMMON $PRE $RANK >> logs/$NAME.log 2>&1; say "exit $NAME rc=$?" ) &
sleep 120
bash snap_eval2.sh $NAME m39 1 2 3 >> $L 2>&1 &
until grep -q '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl 2>/dev/null; do
  sleep 60; pgrep -f "[c]l_overnight3p.py --run $NAME " > /dev/null || { say "$NAME not running"; touch logs/snap_m39.STOP; exit 0; }
done
v=$(grep -h '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
if python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3805 else 1)"; then say "keep $NAME at 6000: $v"; else say "prune $NAME at 6000: $v"; pkill -f "[c]l_overnight3p.py --run $NAME "; touch logs/snap_m39.STOP; exit 0; fi
until [ -f runs/$NAME/snapshots/c3/test_scores.npy ]; do sleep 120; pgrep -f "[c]l_overnight3p.py --run $NAME " > /dev/null || { sleep 300; [ -f runs/$NAME/snapshots/c3/test_scores.npy ] || { say "no c3"; exit 1; }; }; done
say "c3 ready"
for s in 0 1 2 3 4 5; do
  r=fut2full_m39c3_s$s
  [ -f runs/$r/test_scores.npy ] || $PY research_claude/ft_fut2.py --src $NAME/snapshots/c3 --run $r --seed $s --full-p 1.0 >> logs/$r.log 2>&1
  say "$r rc=$?"
done
$PY research_claude/mk_hmatch.py fut2full_m39c3_s0 fut2full_m39c3_s1 fut2full_m39c3_s2 fut2full_m39c3_s3 fut2full_m39c3_s4 fut2full_m39c3_s5 >> $L 2>&1
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H39(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m39c3_s$s:$1"; done; echo "$o"; }
H33=""; for s in 0 1 2 3 4 5; do H33="$H33,hm_fut2full_m33c3_s$s:1"; done
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
for spec in "n9_h12_h37w1 $H12$(H39 1)" "n9_h12_h37w05 $H12$(H39 0.5)" "n9_h33_h37 $H33$(H39 1)" "n9_h12_h37w2 $H12$(H39 2)"; do
  set -- $spec
  [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$2" $PY research_claude/sub_leak_r.py "$CFG" $1 > logs/$1.log 2>&1
  say "$1 $(grep '+corr' logs/$1.log)"
done
say "base rh_hm12_e60: val_all 0.397069 early 0.396581 late 0.397557"
say DONE
