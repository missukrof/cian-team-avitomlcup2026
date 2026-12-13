#!/bin/bash
# When big512 writes its cycle-2 snapshot, fine-tune it on val (2 seeds) next to the running cycle 3.
cd ~/avito_claude
L=logs/h100_nov4.log
until [ -f runs/big512/snapshots/c2/model.pt ]; do sleep 60; done
sleep 30
for k in 0 1; do
  [ -f runs/ftval_big512c2_s$k/test_scores.npy ] && continue
  python3 finetune_t4.py --src big512/snapshots/c2 --run ftval_big512c2_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_big512c2_s$k.log 2>&1
  echo "$(date +%H:%M:%S) side finetune ftval_big512c2_s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_big512c2_s$k.log | tail -1)" >> $L
done
