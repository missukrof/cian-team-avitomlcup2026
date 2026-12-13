#!/bin/bash
# After the screening queue is empty: two full-epoch runs of the best configs (2 at a time), then gentle val fine-tuning.
cd ~/avito_claude
until grep -q 'end s9_' logs/screens.log; do sleep 30; done
pkill -f screen_queue.sh
COMMON="--arch unified --d 384 --layers 6 --heads 8 --stats --head dcn --lr 3e-4 --bf16 --epochs 1 --eval-every 4000 --workers 8 --attn-dropout 0"
/opt/conda/bin/python train_nn_v8.py --run f1_dcn_mlm_s31 $COMMON --mlm 0.3 --seed 31 >> logs/f1_dcn_mlm_s31.log 2>&1 &
/opt/conda/bin/python train_nn_v8.py --run f2_dcn_2ep_s32 $COMMON --seed 32 --epochs 2 >> logs/f2_dcn_s32.log 2>&1 &
wait
for r in f1_dcn_mlm_s31 f2_dcn_2ep_s32; do
  /opt/conda/bin/python finetune3.py --src $r --run ${r}_ftval --lr 1e-5 --epochs 1 >> logs/${r}_ftval.log 2>&1 &
done
wait
echo "$(date +%T) full runs and ft done" >> logs/chain.log
