#!/bin/bash
# H100 05.11: SSL lines (overnight2.py + train_nn_v10.py, lag stats like seed102_lag). Restore if needed, then 4 processes:
#  A seed103_ssl       - resume to 3 cycles; sslpost.sh fine-tunes each snapshot on val and blends;
#  B seed106_ssl       - same recipe, new seed: ensemble member and the seed-noise reference for C and D;
#  C seed107_ssl_nox   - no SSL batches from val/test histories: is the gain from the pretext task or from seeing val/test?
#  D seed108_ssl_nce3  - SSL weight 0.3 instead of 0.1.
# C and D are stopped after the eval at step 18000 (same lr schedule as A/B, compare at 6000/12000/18000).
# log logs/h100_ssl.log, stop before start: touch logs/h100_ssl.STOP
cd ~/avito_claude
L=logs/h100_ssl.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
[ -f logs/h100_ssl.STOP ] && { say STOP; exit 0; }
[ -f work/tmp/avito_claude/RESTORED ] || { say restore; bash restore_t4.sh; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say "restored, $(nvidia-smi --query-gpu=name --format=csv,noheader)"
PY=/opt/conda/bin/python
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume"
SSL="--nce 0.1 --span 0.5 --ssl-extra val,test --ssl-every 4"
line() {  # line NAME SEED ARGS...
  local name=$1 seed=$2; shift 2
  say "start $name"
  $PY overnight2.py --run $name --seed $seed $COMMON "$@" >> logs/$name.log 2>&1
  say "exit $name rc=$? $(grep -h '"snapshot"' runs/$name/train.jsonl 2>/dev/null | grep -o '"val_all": [0-9.]*' | tr '\n' ' ')"
}
stop_at() {  # stop_at NAME STEP: kill the run after its eval at STEP
  until grep -q "\"event\": \"eval\", \"step\": $2," runs/$1/train.jsonl 2>/dev/null; do sleep 60; done
  say "$1 eval $2 reached: $(grep -h '"eval"' runs/$1/train.jsonl | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
  pkill -f "[o]vernight2.py --run $1 "
}
line seed103_ssl 103 $SSL &
sleep 5
nohup bash sslpost.sh > /dev/null 2>&1 &
line seed106_ssl 106 $SSL &
line seed107_ssl_nox 107 --nce 0.1 --span 0.5 &
line seed108_ssl_nce3 108 --nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 &
stop_at seed107_ssl_nox 18000 &
stop_at seed108_ssl_nce3 18000 &
wait
say DONE
