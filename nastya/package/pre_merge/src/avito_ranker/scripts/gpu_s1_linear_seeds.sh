#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
grep -q "def fp32_out" avito_ranker/nn/ranker.py || { echo "old code: unzip the current avito-ranker-code.zip first"; exit 1; }
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
need_free_gb 3 || exit 1
S1LIN=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5)
step s1lin_ep4_s2 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 --seed 2 "${S1LIN[@]}"
step s1lin_ep4_s3 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 --seed 3 "${S1LIN[@]}"
step s1lin_ep6_s0 $AR --config $C nn-train --label NN_BNEG40_ep6 --epochs 6 --seed 0 "${S1LIN[@]}"
V=b_hist_tower_pd0.3_aux0.5
scripts/pack_results.sh s1_linear_seeds NN_BNEG40_ep4_${V}_s2 NN_BNEG40_ep4_${V}_s3 NN_BNEG40_ep6_${V}_s0
echo "[$(ts)] S1-linear seeds done"
