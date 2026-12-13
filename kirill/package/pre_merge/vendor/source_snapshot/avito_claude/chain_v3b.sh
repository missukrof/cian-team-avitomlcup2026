#!/bin/bash
# Wait for item stats, smoke-test the stats model, then train it (concurrently with other runs on the A100).
cd ~/avito_claude
while [ ! -f work/tmp/avito_claude/packed/test/c_stats.npy ]; do sleep 20; done
sleep 10
echo "$(date -u +%FT%T) stats ready" >> logs/chain.log
rm -rf runs/smoke_stats
if /opt/conda/bin/python train_nn_v2.py --run smoke_stats --stats --max-steps 30 --eval-every 1000 --workers 4 >> logs/smoke_stats.log 2>&1; then
  echo "$(date -u +%FT%T) smoke ok, start v3" >> logs/chain.log
  /opt/conda/bin/python train_nn_v2.py --run v3_d256_stats --d 256 --heads 8 --blocks 3 --hist-layers 2 --lr 7e-4 \
    --epochs 1 --eval-every 3000 --workers 8 --stats --seed 2 >> logs/v3_d256_stats.log 2>&1
  echo "$(date -u +%FT%T) end v3 rc=$?" >> logs/chain.log
else
  echo "$(date -u +%FT%T) smoke FAILED" >> logs/chain.log
fi
