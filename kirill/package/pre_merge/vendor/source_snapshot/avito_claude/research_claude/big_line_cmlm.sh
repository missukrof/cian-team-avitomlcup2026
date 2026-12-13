#!/bin/bash
# 09.11 claude: копия big_line.sh с set-MLM по кандидатам (research_claude/cmlm_overnight3p.py --cmlm CMLM, 7-й аргумент; по умолчанию 1.0).
# 08.11 claude: одна линия рецепта seed137 (предобучение 60 000, MLM/NCE у историй >= 64 событий, 3 цикла) другого размера.
# big_line.sh SEED D LAYERS TAG [WAIT_PATTERN WAIT_LOG]: ждёт строку WAIT_PATTERN в WAIT_LOG (если задана), учит seed<SEED>_d<D>L<LAYERS>,
# перезапуск с --resume до 3 раз при падении; отсечка заранее: eval 6000 < 0.3810 -> стоп. Затем дообучения снимков (snap_eval2, тег m<TAG>),
# fut2full c3 x 6 сидов, hm_ и смеси против отправленной n7b_h12_h37w6 (val 0.398855 / 0.399022 / 0.398689). Лог logs/big_<TAG>.log.
export MLM_MIN_LEN=64
SEED=$1; D=$2; LY=$3; TAG=$4; WP=$5; WL=$6; CMLM=${7:-1.0}
cd ~/avito_claude
NAME=seed${SEED}_d${D}L${LY}_preM60L64_cmlm
L=logs/big_$TAG.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
if [ -n "$WP" ]; then until grep -q "$WP" $WL 2>/dev/null; do sleep 120; done; fi
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 3 --amp bf16 --resume --compile-layers --d $D --layers $LY --heads 8"
PRE="--pretrain 60000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
say "start $NAME"
(
  for t in 1 2 3 4; do
    [ -f runs/$NAME/DONE ] || [ -f runs/$NAME/PRUNED ] && break
    $PY research_claude/cmlm_overnight3p.py --run $NAME --seed $SEED $COMMON $PRE $RANK --cmlm $CMLM >> logs/$NAME.log 2>&1; say "exit $NAME try $t rc=$?"
    sleep 30
  done
) &
TRAIN=$!
sleep 120
bash snap_eval2.sh $NAME m$TAG 1 2 3 >> $L 2>&1 &
until grep -q '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl 2>/dev/null; do
  sleep 60; kill -0 $TRAIN 2>/dev/null || { say "$NAME training loop ended before eval 6000"; touch logs/snap_m$TAG.STOP; exit 1; }
done
v=$(grep -h '"event": "eval", "step": 6000,' runs/$NAME/train.jsonl | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
if python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3810 else 1)"; then say "keep $NAME at 6000: $v"; else say "prune $NAME at 6000: $v"; touch runs/$NAME/PRUNED logs/snap_m$TAG.STOP; pkill -f "[c]mlm_overnight3p.py --run $NAME "; exit 0; fi
wait $TRAIN
[ -f runs/$NAME/snapshots/c3/test_scores.npy ] || { say "no c3"; exit 1; }
say "c3 ready"
for s in 0 1 2 3 4 5; do
  r=fut2full_m${TAG}c3_s$s
  [ -f runs/$r/test_scores.npy ] || $PY research_claude/ft_fut2.py --src $NAME/snapshots/c3 --run $r --seed $s --full-p 1.0 >> logs/$r.log 2>&1
  say "$r rc=$?"
done
$PY research_claude/mk_hmatch.py $(for s in 0 1 2 3 4 5; do echo -n "fut2full_m${TAG}c3_s$s "; done) >> $L 2>&1
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
for spec in "b${TAG}_h37w6_w3 $H12$(H 37 6)$(H $TAG 3)" "b${TAG}_h37w6_w6 $H12$(H 37 6)$(H $TAG 6)" "b${TAG}_only_w6 $H12$(H $TAG 6)" "b${TAG}_h37w3_w3 $H12$(H 37 3)$(H $TAG 3)"; do
  set -- $spec
  [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$2" $PY research_claude/sub_leak_r.py "$CFG" $1 > logs/$1.log 2>&1
  say "$1 $(grep '+corr' logs/$1.log)"
done
say "base n7b_h12_h37w6 (public 0.395677): val_all 0.398855 early 0.399022 late 0.398689"
say DONE
