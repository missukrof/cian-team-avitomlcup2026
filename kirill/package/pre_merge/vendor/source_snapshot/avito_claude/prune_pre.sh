#!/bin/bash
# 05.11: stop phase-2 lines of h100_pre.sh that are not ahead at step 6000 (seed108_ssl_nce3 0.37542, seed115_ssl_nce3 0.37608):
# a line with val_all < 0.3754 at 6000 is stopped; if both are stopped, seed115_ssl_nce3 is resumed (h100_nce.sh recipe) with its snap_eval.
cd ~/avito_claude
L=logs/h100_pre.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
TH=0.3754
v6() { grep -h '"event": "eval", "step": 6000,' runs/$1/train.jsonl 2>/dev/null | grep -o '"val_all": [0-9.]*' | grep -o '[0-9.]*$'; }
killed=0
for n in seed117_pre1_nce3 seed118_pre2_nce3; do
  until [ -n "$(v6 $n)" ]; do sleep 60; done
  v=$(v6 $n)
  if python3 -c "import sys; sys.exit(0 if $v < $TH else 1)"; then
    say "prune $n at 6000: $v < $TH, stopped"; pkill -f "[o]vernight2.py --run $n "; killed=$((killed+1))
  else
    say "keep $n at 6000: $v"
  fi
done
if [ $killed -eq 2 ]; then
  say "both pretrain lines stopped, resume seed115_ssl_nce3"
  nohup /opt/conda/bin/python overnight2.py --run seed115_ssl_nce3 --seed 115 --cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 \
    --amp bf16 --resume --span 0.5 --ssl-extra val,test --ssl-every 4 --nce 0.3 >> logs/seed115_ssl_nce3.log 2>&1 &
  sleep 5; nohup bash snap_eval.sh seed115_ssl_nce3 n3b 1 2 3 > /dev/null 2>&1 &
fi
