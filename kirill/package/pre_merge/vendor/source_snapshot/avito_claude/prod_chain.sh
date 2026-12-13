#!/bin/bash
# GBDT on val with the categorical fix, then prod-imitator probe (train3 features on GPU, small). log logs/prod_chain.log
cd ~/avito_claude
L=logs/prod_chain.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
NETS=ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,seed102_lag/snapshots/c3:2
say "gbdt_val v2"
python3 gbdt_val.py --run gbdtval_v2 --nets $NETS > logs/gbdtval_v2.log 2>&1; say "gbdt_val rc=$?"; grep -h '^{' logs/gbdtval_v2.log >> $L
[ -f work/tmp/avito_claude/gbdt/train3/X.npy ] || { say "feats train3"; python3 gbdt_feats.py --split train --days 3 --feeds 60000 --name train3 > logs/feats_train3.log 2>&1; say "feats rc=$?"; }
python3 prod_probe.py --nets $NETS > logs/prod_probe.log 2>&1; say "prod_probe rc=$?"; grep -h '^{' logs/prod_probe.log >> $L
say DONE
