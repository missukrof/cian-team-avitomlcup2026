#!/bin/bash
# 05.11: more GPU to mask pretraining. If seed117 (pre1_mask init) holds its lead at 12000 (>= 0.3810; seed115 0.38059, seed108 0.37976),
# wait for seed103 c4 snapshot, stop seed103 (cycle 4 flat vs c3) and start seed125_pre1b from the same pre1_mask init (new ranking seed).
cd ~/avito_claude
L=logs/h100_mask2.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
until grep -q '"event": "eval", "step": 12000,' runs/seed117_pre1_nce3/train.jsonl 2>/dev/null; do sleep 60; done
v=$(grep -h '"event": "eval", "step": 12000,' runs/seed117_pre1_nce3/train.jsonl | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2)
python3 -c "import sys; sys.exit(0 if float('$v') >= 0.3810 else 1)" || { say "seed117 at 12000 $v < 0.3810, no extra mask line"; exit 0; }
say "seed117 at 12000 $v, waiting for seed103 c4"
until [ -f runs/seed103_ssl/snapshots/c4/test_scores.npy ]; do sleep 60; done
sleep 30
pkill -f "[o]vernight2.py --run seed103_ssl "
say "seed103 stopped after c4 snapshot; start seed125_pre1b"
$PY overnight2.py --run seed125_pre1b --seed 125 --cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume \
  --init runs/pre1_mask/snapshots/c1/model.pt --nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 >> logs/seed125_pre1b.log 2>&1
say "exit seed125_pre1b rc=$?"
