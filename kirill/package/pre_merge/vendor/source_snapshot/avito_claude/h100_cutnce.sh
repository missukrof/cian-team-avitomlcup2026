#!/bin/bash
# H100 05.11: Fable top-2 together - cut objective (--cut 0.5, fable_overnight3.py) with SSL weight 0.3 (--nce 0.3, as seed108_ssl_nce3).
# Starts when seed103_ssl has finished (after c3), stopped after the eval at step 18000.
# Compare seed103_ssl 0.37496 / 0.37855 / 0.38170, seed108_ssl_nce3, seed111_ssl_cut05. log logs/h100_ssl.log, stop before start: touch logs/h100_cutnce.STOP
cd ~/avito_claude
L=logs/h100_ssl.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
while pgrep -f "[o]vernight2.py --run seed103_ssl " > /dev/null; do [ -f logs/h100_cutnce.STOP ] && exit 0; sleep 60; done
[ -f logs/h100_cutnce.STOP ] && { say "cutnce STOP"; exit 0; }
N=seed114_ssl_cut05_nce3
say "start $N"
/opt/conda/bin/python fable_overnight3.py --run $N --seed 114 --cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume \
  --nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0.5 >> logs/$N.log 2>&1 &
until grep -q '"event": "eval", "step": 18000,' runs/$N/train.jsonl 2>/dev/null; do sleep 60; pgrep -f "[f]able_overnight3.py --run $N " > /dev/null || break; done
say "$N eval: $(grep -h '"eval"' runs/$N/train.jsonl 2>/dev/null | grep -o '"step": [0-9]*, "val_all": [0-9.]*' | tr '\n' ' ')"
pkill -f "[f]able_overnight3.py --run $N "
