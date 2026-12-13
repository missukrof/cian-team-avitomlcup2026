#!/bin/bash
cd ./cup2
while ! grep -q "done train" logs/feats2.log; do sleep 10; done
ulimit -v 110000000
GB=./tmp/cup2/gb2 LEAVES=127 $PY gbdt.py gb3_lm rank_xendcg 300 60 > logs/gb3.log 2>&1
