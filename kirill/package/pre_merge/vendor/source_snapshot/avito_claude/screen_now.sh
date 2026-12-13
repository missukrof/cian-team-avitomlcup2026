#!/bin/bash
# usage: screen_now.sh NAME "extra args" -- freeze long runs, run one 6000-step screen alone on the GPU, resume long runs.
cd ~/avito_claude
NAME=$1; EXTRA=$2
LONG="u7_d384_l6_stats_dcn|f1_dcn_mlm_s31|f2_dcn_2ep_s32"
for p in $(pgrep -f "train_nn_v[0-9].py --run ($LONG)"); do kill -STOP $p; done
COMMON="--arch unified --d 384 --layers 6 --heads 8 --stats --lr 3e-4 --bf16 --max-steps 6000 --warmup 600 --eval-every 3000 --workers 8 --seed 21 --attn-dropout 0"
echo "$(date +%T) start $NAME" >> logs/screens.log
/opt/conda/bin/python train_nn_v9.py --run scr_$NAME $COMMON $EXTRA >> logs/scr_$NAME.log 2>&1
echo "$(date +%T) end $NAME $(grep EVAL logs/scr_$NAME.log | tail -1 | cut -c1-120)" >> logs/screens.log
for p in $(pgrep -f "train_nn_v[0-9].py --run ($LONG)"); do kill -CONT $p; done
