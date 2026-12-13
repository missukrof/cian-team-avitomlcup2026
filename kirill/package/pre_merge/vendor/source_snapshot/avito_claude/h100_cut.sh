#!/bin/bash
# H100 05.11: SSL with cut-depth targets (Fable review, item 1 + fact 2): in SSL-only batches every event fresher than a random cut
# (1..64) is hidden, targets are the 16 events right after the visible part; one SSL batch per 2 micro-batches; ranking batches as
# seed103_ssl (span 0.5). Stopped after the eval at step 18000 (compare seed103_ssl 0.38170 at 18000, seed109_ssl_dense, seed108_ssl_nce3).
cd ~/avito_claude
L=logs/h100_ssl.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
N=seed110_ssl_cut
say "start $N"
AV_SSL_CUT=64 /opt/conda/bin/python overnight2c.py --run $N --seed 110 --cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 \
  --amp bf16 --resume --nce 0.1 --span 0.5 --ssl-extra val,test --ssl-every 2 >> logs/$N.log 2>&1 &
until grep -q '"event": "eval", "step": 18000,' runs/$N/train.jsonl 2>/dev/null; do sleep 60; pgrep -f "[o]vernight2c.py --run $N " > /dev/null || break; done
say "$N eval: $(grep -h '"eval"' runs/$N/train.jsonl 2>/dev/null | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
pkill -f "[o]vernight2c.py --run $N "
