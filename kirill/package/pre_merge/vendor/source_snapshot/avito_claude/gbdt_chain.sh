#!/bin/bash
# GBDT ranker: features for val, test, last train days, then LightGBM. Log: logs/gbdt_chain.log
cd ~/avito_claude
L=logs/gbdt_chain.log
step() { echo "$(date +%T) start $1" >> $L; "${@:2}" >> logs/gbdt_$1.log 2>&1; echo "$(date +%T) end $1 rc=$?" >> $L; tail -1 logs/gbdt_$1.log | cut -c1-300 >> $L; }
step feats_val python3 gbdt_feats.py --split val
step feats_test python3 gbdt_feats.py --split test
step feats_train3 python3 gbdt_feats.py --split train --days 3 --feeds 80000 --name train3
echo "$(date +%T) FEATS DONE" >> $L
