#!/bin/bash
# Wait until the v2 training process exits and item stats exist, then train the large model with stats.
cd ~/avito_claude
while kill -0 54430 2>/dev/null; do sleep 30; done
while [ ! -f work/tmp/avito_claude/packed/test/c_stats.npy ]; do sleep 30; done
echo "$(date -u +%FT%T) start v3" >> logs/chain.log
/opt/conda/bin/python train_nn_v2.py --run v3_d256_stats --d 256 --heads 8 --blocks 3 --hist-layers 2 --lr 7e-4 \
  --epochs 1 --eval-every 3000 --stats >> logs/v3_d256_stats.log 2>&1
echo "$(date -u +%FT%T) end v3 rc=$?" >> logs/chain.log
