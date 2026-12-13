#!/bin/bash
# After u2 finishes: three gentle recency fine-tuning variants in parallel.
cd ~/avito_claude
until grep -q '^DONE' logs/u2_d384_l6.log; do sleep 30; done
echo "$(date +%T) ft2 start" >> logs/chain.log
/opt/conda/bin/python finetune2.py --src u2_d384_l6 --run u2_ft2a_val_lr1e5 --lr 1e-5 >> logs/u2_ft2a.log 2>&1 &
/opt/conda/bin/python finetune2.py --src u2_d384_l6 --run u2_ft2b_val3d_lr1e5 --lr 1e-5 --train-days 3 >> logs/u2_ft2b.log 2>&1 &
/opt/conda/bin/python finetune2.py --src u2_d384_l6 --run u2_ft2c_val3d_lr3e5 --lr 3e-5 --train-days 3 >> logs/u2_ft2c.log 2>&1 &
wait
echo "$(date +%T) ft2 end" >> logs/chain.log
