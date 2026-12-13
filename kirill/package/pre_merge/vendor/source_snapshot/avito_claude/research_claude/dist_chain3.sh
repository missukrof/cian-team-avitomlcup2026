#!/bin/bash
# 07.11: clean-teacher distillation, more students. Teacher = 5 raw snapshots (cache from dist_chain2).
cd ~/avito_claude
L=logs/dist_chain.log
T=seed136_preM60L64/snapshots/c3,seed133_preM60k/snapshots/c3,seed124_preM15k/snapshots/c2,seed117_pre1_nce3/snapshots/c3,seed130_preM30k/snapshots/c3
run1() {  # name src alpha extra
  R=$1
  [ -f runs/$R/model.pt ] || /opt/conda/bin/python research_claude/dist_train2.py --src $2 --run $R --alpha $3 --teachers $T $4 >> logs/$R.log 2>&1
  echo "$(date -u +%H:%M:%S) $R distill rc=$?" >> $L
  [ -f runs/ftval_$R/test_scores.npy ] || /opt/conda/bin/python finetune_t4v10.py --src $R --run ftval_$R --lr 1e-05 --epochs 1 --seed 0 >> logs/ftval_$R.log 2>&1
  echo "$(date -u +%H:%M:%S) ftval_$R rc=$?" >> $L
}
run1 dist_m36_raw5_a02 seed136_preM60L64/snapshots/c3 0.2
run1 dist_m33_raw5_a02 seed133_preM60k/snapshots/c3 0.2
run1 dist_m33_raw5_a05 seed133_preM60k/snapshots/c3 0.5
run1 dist_m36_raw5_a02_n300 seed136_preM60L64/snapshots/c3 0.2 "--n-feeds 300000"
echo "$(date -u +%H:%M:%S) DONE3" >> $L
