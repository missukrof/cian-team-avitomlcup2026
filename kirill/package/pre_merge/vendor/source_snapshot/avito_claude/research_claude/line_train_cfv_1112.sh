#!/bin/bash
# 12.11 claude: full line with own item vectors in the tokens (--cfv 1, net research_claude/cfv_train_nn.py, tables AV_CFVDIR, default cf1111).
# No own pretraining: the ranking phase (3 cycles, batch 128 x 1, the recipe of line_train_k3_b128_1111.sh without K3) starts from the
# end-of-pretraining snapshot of line 145, exactly as the short probes cfv_s7 / cfv_s8 (the vector layer starts at zero).
# line_train_cfv_1112.sh SEED D LAYERS TAG; run runs/seed<SEED>_d<D>L<LAYERS>_init145p10_cfv, log logs/big_<TAG>.log. D, LAYERS must be 512, 10.
export MLM_MIN_LEN=64
SEED=$1; D=$2; LY=$3; TAG=$4
cd ~/avito_claude
NAME=seed${SEED}_d${D}L${LY}_init145p10_cfv
L=logs/big_$TAG.log; TR=research_claude/hp_overnight3p_v7.py
INIT=runs/seed145_d512L10_preM60L64_cmlm/snapshots/p10/model.pt
CF=${AV_CFVDIR:-$HOME/avito_claude/research_claude/cf1111}
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
[ -f $INIT ] || { say "no $INIT"; exit 1; }
[ -f $CF/item_factors.npy ] && [ -f $CF/item_ids.npy ] || { say "no vectors in $CF"; exit 1; }
cat $CF/item_factors.npy $CF/item_ids.npy > /dev/null
ARGS="--run $NAME --seed $SEED --cycles 3 --train-stats c_stats_lag.npy --local-only --workers 3 --amp bf16 --resume --compile-layers --d $D --layers $LY --heads 8"
ARGS="$ARGS --eval-every 6000 --nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0 --cmlm 1.0 --cfv 1 --init $INIT --micro 128 --accum 1"
J=runs/$NAME/train.jsonl
say "start $NAME (line_train_cfv_1112.sh), vectors $CF"
(
  for t in 1 2 3 4; do
    [ -f runs/$NAME/DONE ] || [ -f runs/$NAME/PRUNED ] && break
    $PY $TR $ARGS >> logs/$NAME.log 2>&1; say "exit $NAME try $t rc=$?"
    sleep 30
  done
) &
TRAIN=$!
until grep -q '"event": "eval", "step": 6000,' $J 2>/dev/null; do
  sleep 60; kill -0 $TRAIN 2>/dev/null || { say "$NAME training loop ended before eval 6000"; exit 1; }
done
v=$(grep -h '"event": "eval", "step": 6000,' $J | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
if python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3810 else 1)"; then say "keep $NAME at 6000: $v"; else say "prune $NAME at 6000: $v"; touch runs/$NAME/PRUNED; pkill -f "[h]p_overnight3p_v7.py --run $NAME "; exit 0; fi
wait $TRAIN
[ -f runs/$NAME/snapshots/c3/test_scores.npy ] && say "c3 ready" || say "no c3"
