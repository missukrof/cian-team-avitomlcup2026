#!/bin/bash
# fable 05.11: history pretraining at full SSL weight, then the ranking line (fable_overnight3.py --pretrain, fable_train_nn_v11.py).
# Phase 1 (24000 optimizer steps, every micro-batch is an SSL batch: train histories + one val/test history batch per 2,
#   loss = 1.0 * InfoNCE + 0.3 * MLM, no ranking loss, cut d~U{0..64} k~U{1..16} on half of the sequences, own cosine schedule,
#   EMA snapshots runs/NAME/snapshots/p1..p4 every 6000 steps, no predictions).
# Phase 2 (same process, from the EMA weights of p4 with a fresh optimizer = --init runs/NAME/snapshots/p4/model.pt): the seed108
#   recipe, 3 cycles, --nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4, lag stats, no cut; stopped after the eval at
#   ranking step 18000 (checkpoint stays, continue with the same command without stop_at: --resume is in COMMON).
# Compare val_all at 6000 / 12000 / 18000 with seed108_ssl_nce3 0.37542 / 0.37976 / 0.38293 and seed103_ssl 0.37496 / 0.37855 / 0.38170.
#   A  seed121_preA_cut05  pretraining targets = every hidden event of [d, d + k)
#   B  seed122_preB_t568   --cut-types 5,6,8: targets only events of types 5, 6, 8, k counts such events (window 64 after d)
#   C  seed123_preC_set    --cut-set: multi-positive InfoNCE, any of the k next events is a hit (logs/fable_window_probe.json:
#                          with the exact target 27% of the cut queries put another event of the same window first)
# Usage: bash fable_h100_pretrain.sh [A|B|C|all|both]   (all = A, B, C in parallel; both = A and B)
# log logs/fable_h100_pretrain.log; stop before start: touch logs/fable_h100_pretrain.STOP; stop a line: pkill -f "fable_overnight3.py --run NAME "
cd ~/avito_claude
L=logs/fable_h100_pretrain.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
[ -f logs/fable_h100_pretrain.STOP ] && { say STOP; exit 0; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say "start, $(nvidia-smi --query-gpu=name --format=csv,noheader)"
PY=/opt/conda/bin/python
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume"
PRE="--pretrain 24000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0.5 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
line() {  # line NAME SEED ARGS...
  local name=$1 seed=$2; shift 2
  say "start $name $*"
  $PY fable_overnight3.py --run $name --seed $seed $COMMON $PRE $RANK "$@" >> logs/$name.log 2>&1
  say "exit $name rc=$? $(grep -h '"eval"\|"snapshot"' runs/$name/train.jsonl 2>/dev/null | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
}
stop_at() {  # stop_at NAME STEP: kill the run after its ranking eval at STEP (pretraining events are "pretrain_snapshot", not "eval")
  until grep -q "\"event\": \"eval\", \"step\": $2," runs/$1/train.jsonl 2>/dev/null; do
    sleep 60; pgrep -f "[f]able_overnight3.py --run $1 " > /dev/null || return
  done
  say "$1 eval $2 reached: $(grep -h '"eval"' runs/$1/train.jsonl | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
  pkill -f "[f]able_overnight3.py --run $1 "
}
W=${1:-all}
case $W in
  A|both|all) line seed121_preA_cut05 121 & stop_at seed121_preA_cut05 18000 & ;;
esac
case $W in
  B|both|all) line seed122_preB_t568 122 --cut-types 5,6,8 & stop_at seed122_preB_t568 18000 & ;;
esac
case $W in
  C|all) line seed123_preC_set 123 --cut-set & stop_at seed123_preC_set 18000 & ;;
esac
wait
say DONE
