#!/bin/bash
# 07.11: clean teacher - raw pre-trained snapshots (no val fine-tune), so the val OOF of the student is not contaminated by val labels.
cd ~/avito_claude
L=logs/dist_chain.log
until grep -q DONE $L; do sleep 60; done
T=seed136_preM60L64/snapshots/c3,seed133_preM60k/snapshots/c3,seed124_preM15k/snapshots/c2,seed117_pre1_nce3/snapshots/c3,seed130_preM30k/snapshots/c3
R=dist_m36_raw5_a05
[ -f runs/$R/model.pt ] || /opt/conda/bin/python research_claude/dist_train2.py --src seed136_preM60L64/snapshots/c3 --run $R --alpha 0.5 --teachers $T >> logs/$R.log 2>&1
echo "$(date -u +%H:%M:%S) $R distill rc=$?" >> $L
[ -f runs/ftval_$R/test_scores.npy ] || /opt/conda/bin/python finetune_t4v10.py --src $R --run ftval_$R --lr 1e-05 --epochs 1 --seed 0 >> logs/ftval_$R.log 2>&1
echo "$(date -u +%H:%M:%S) ftval_$R rc=$?" >> $L
echo "$(date -u +%H:%M:%S) DONE2" >> $L
