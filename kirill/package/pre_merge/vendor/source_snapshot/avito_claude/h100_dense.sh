#!/bin/bash
# H100 05.11: denser SSL (Fable review, item 1) - span on every sequence and one SSL batch per 2 train micro-batches;
# starts when h100_post.sh finished trunc + coldw, stopped after the eval at step 18000 (compare seed103_ssl 0.38170, seed108_ssl_nce3).
# log logs/h100_ssl.log, stop before start: touch logs/h100_dense.STOP
cd ~/avito_claude
L=logs/h100_ssl.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
until grep -q 'coldw done' logs/h100_post.log 2>/dev/null; do [ -f logs/h100_dense.STOP ] && exit 0; sleep 60; done
[ -f logs/h100_dense.STOP ] && { say "dense STOP"; exit 0; }
N=seed109_ssl_dense
say "start $N"
/opt/conda/bin/python overnight2.py --run $N --seed 109 --cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume \
  --nce 0.1 --span 1.0 --ssl-extra val,test --ssl-every 2 >> logs/$N.log 2>&1 &
until grep -q '"event": "eval", "step": 18000,' runs/$N/train.jsonl 2>/dev/null; do sleep 60; pgrep -f "[o]vernight2.py --run $N " > /dev/null || break; done
say "$N eval: $(grep -h '"eval"' runs/$N/train.jsonl 2>/dev/null | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
pkill -f "[o]vernight2.py --run $N "
