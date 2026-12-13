#!/bin/bash
# H100 05.11 ~15:40: seed103_ssl keeps growing per cycle (snapshots 0.38245 / 0.38553 / 0.38740) - resume it to 5 cycles (SGDR, peak x0.7
# per cycle), same recipe; snapshots c4, c5 are evaluated by snap_eval.sh (tag s103). log logs/h100_ssl.log
cd ~/avito_claude
L=logs/h100_ssl.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
N=seed103_ssl
say "start $N to 5 cycles"
/opt/conda/bin/python overnight2.py --run $N --seed 103 --cycles 5 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume \
  --nce 0.1 --span 0.5 --ssl-extra val,test --ssl-every 4 >> logs/$N.log 2>&1
say "exit $N rc=$? $(grep -h '"snapshot"' runs/$N/train.jsonl | grep -o '"val_all": [0-9.]*' | tr '\n' ' ')"
