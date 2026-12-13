#!/bin/bash
# After restore.sh has packed the data: item stats on CPU, three unified transformers on the GPU.
cd ~/avito_claude
until grep -q packed ~/restore.log; do sleep 20; done
mkdir -p logs
echo "$(date +%T) start runs" >> logs/chain.log
nohup /opt/conda/bin/python stats.py >> logs/stats_h100.log 2>&1 &
COMMON="--arch unified --heads 8 --lr 3e-4 --bf16 --epochs 1 --eval-every 3000 --workers 5 --seed 21"
nohup /opt/conda/bin/python train_nn_v4.py --run u2_d384_l6 --d 384 --layers 6 $COMMON >> logs/u2_d384_l6.log 2>&1 &
nohup /opt/conda/bin/python train_nn_v4.py --run u3_d384_l6_pdrop --d 384 --layers 6 --pos-drop 0.2 $COMMON >> logs/u3_d384_l6_pdrop.log 2>&1 &
nohup /opt/conda/bin/python train_nn_v4.py --run u4_d512_l8 --d 512 --layers 8 $COMMON >> logs/u4_d512_l8.log 2>&1 &
wait
echo "$(date +%T) all runs ended" >> logs/chain.log
