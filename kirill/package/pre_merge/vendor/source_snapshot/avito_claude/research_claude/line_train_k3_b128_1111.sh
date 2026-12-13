#!/bin/bash
# 11.11 claude: copy of research_claude/line_train_k3_1110.sh. Pretraining continues at batch 64 x 2 (the recipe of the lines); the ranking
# phase runs at batch 128 x 1 (same optimizer steps and feeds per step, checked 11.11 on three seeds: not worse, faster).
# The trainer is stopped right after the event pretrain_done (its checkpoint is saved before the event) and resumed with --micro 128 --accum 1.
# line_train_k3_b128_1111.sh SEED D LAYERS TAG; run runs/seed<SEED>_d<D>L<LAYERS>_preM60L64_cmlm2_k3past, log logs/big_<TAG>.log.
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
ARGS="--run $NAME --seed $SEED $COMMON $PRE $RANK --cmlm 1.0 --k3 1 --k3-train train_c_k3_pastb.npy"
J=runs/$NAME/train.jsonl
pdone() { grep -q '"event": "pretrain_done"' $J 2>/dev/null; }
say "start $NAME (line_train_k3_b128_1111.sh)"
for t in 1 2 3 4; do
  pdone && break
  $PY $TR $ARGS >> logs/$NAME.log 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do
    if pdone; then kill $P; sleep 6; pkill -f "[k]3_overnight3p_v2.py --run $NAME "; break; fi
    sleep 5
  done
  wait $P 2>/dev/null
  pdone || { say "pretraining try $t ended without pretrain_done"; sleep 30; }
done
pdone || { say "$NAME no pretrain_done"; exit 1; }
[ -f runs/$NAME/config_pretrain_64x2.json ] || cp runs/$NAME/config.json runs/$NAME/config_pretrain_64x2.json
say "pretrain_done $NAME, ranking phase at batch 128 x 1"
sleep 5
(
  for t in 1 2 3 4; do
    [ -f runs/$NAME/DONE ] || [ -f runs/$NAME/PRUNED ] && break
    $PY $TR $ARGS --micro 128 --accum 1 >> logs/$NAME.log 2>&1; say "exit $NAME try $t rc=$?"
    sleep 30
  done
) &
TRAIN=$!
until grep -q '"event": "eval", "step": 6000,' $J 2>/dev/null; do
  sleep 60; kill -0 $TRAIN 2>/dev/null || { say "$NAME training loop ended before eval 6000"; exit 1; }
done
v=$(grep -h '"event": "eval", "step": 6000,' $J | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
if python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3810 else 1)"; then say "keep $NAME at 6000: $v"; else say "prune $NAME at 6000: $v"; touch runs/$NAME/PRUNED; pkill -f "[k]3_overnight3p_v2.py --run $NAME "; exit 0; fi
wait $TRAIN
[ -f runs/$NAME/snapshots/c3/test_scores.npy ] && say "c3 ready" || say "no c3"
