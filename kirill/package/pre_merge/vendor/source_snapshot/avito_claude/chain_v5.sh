#!/bin/bash
# After v2a frees GPU share and stats exist: smoke-test the optimised script, then train v5 (stats, batch 256, bf16, EMA) and fine-tune it.
cd ~/avito_claude
until grep -q '^DONE' logs/v2a_d256_b3_h2.log 2>/dev/null; do sleep 30; done
while [ ! -f work/tmp/avito_claude/packed/test/c_stats.npy ]; do sleep 20; done
rm -rf runs/smoke_v5
if /opt/conda/bin/python train_nn_v3.py --run smoke_v5 --stats --bf16 --batch 256 --max-steps 30 --eval-every 1000 --workers 4 >> logs/smoke_v5.log 2>&1; then
  echo "$(date -u +%FT%T) smoke v5 ok, start v5" >> logs/chain.log
  /opt/conda/bin/python train_nn_v3.py --run v5_d256_stats_b256 --d 256 --heads 8 --blocks 3 --hist-layers 2 --lr 1e-3 \
    --batch 256 --bf16 --epochs 1 --eval-every 2000 --workers 10 --stats --seed 5 >> logs/v5_d256_stats_b256.log 2>&1
  echo "$(date -u +%FT%T) end v5 rc=$?" >> logs/chain.log
  ./chain_ft.sh v5_d256_stats_b256
else
  echo "$(date -u +%FT%T) smoke v5 FAILED" >> logs/chain.log
fi
