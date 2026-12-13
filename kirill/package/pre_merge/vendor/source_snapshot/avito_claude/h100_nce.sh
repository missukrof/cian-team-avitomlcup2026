#!/bin/bash
# H100 05.11 ~14:40: SSL weight is the lever (seed108_ssl_nce3 0.38293 vs seed103_ssl 0.38170 at 18000; cut lines no gain).
# seed108_ssl_nce3 resumed to 3 cycles; seed115_ssl_nce3 second seed, 3 cycles; seed116_ssl_nce1 (--nce 1.0) stopped after eval 18000.
cd ~/avito_claude
L=logs/h100_ssl.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume --span 0.5 --ssl-extra val,test --ssl-every 4"
line() { local n=$1 s=$2; shift 2; say "start $n $*"; $PY overnight2.py --run $n --seed $s $COMMON "$@" >> logs/$n.log 2>&1; say "exit $n rc=$? $(grep -h '"snapshot"' runs/$n/train.jsonl | grep -o '"val_all": [0-9.]*' | tr '\n' ' ')"; }
line seed108_ssl_nce3 108 --nce 0.3 &
line seed115_ssl_nce3 115 --nce 0.3 &
line seed116_ssl_nce1 116 --nce 1.0 &
N=seed116_ssl_nce1
until grep -q '"event": "eval", "step": 18000,' runs/$N/train.jsonl 2>/dev/null; do sleep 60; pgrep -f "[o]vernight2.py --run $N " > /dev/null || break; done
say "$N eval: $(grep -h '"eval"' runs/$N/train.jsonl 2>/dev/null | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
pkill -f "[o]vernight2.py --run $N "
wait
