#!/bin/bash
# Wait for item stats, smoke-test stats path of the stable script, train v7 and fine-tune it on val.
cd ~/avito_claude
while [ ! -f work/tmp/avito_claude/packed/test/c_stats.npy ]; do sleep 20; done
sleep 10
rm -rf runs/smoke_v7
if /opt/conda/bin/python train_nn_v3.py --run smoke_v7 --stats --bf16 --lr 3e-4 --max-steps 20 --eval-every 1000 --workers 4 >> logs/smoke_v7.log 2>&1; then
  echo "$(date -u +%FT%T) smoke v7 ok, start v7" >> logs/chain.log
  /opt/conda/bin/python train_nn_v3.py --run v7_d256_stats --d 256 --heads 8 --blocks 3 --hist-layers 2 --lr 3e-4 --bf16 \
    --epochs 1 --eval-every 3000 --workers 10 --stats --seed 7 >> logs/v7_d256_stats.log 2>&1
  echo "$(date -u +%FT%T) end v7 rc=$?" >> logs/chain.log
  ./chain_ft.sh v7_d256_stats
else
  echo "$(date -u +%FT%T) smoke v7 FAILED" >> logs/chain.log
fi
