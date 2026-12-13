#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; L=NN_BNEG40_ep4
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
RECIPE=(--config $C nn-train --label $L --history --epochs 4 --num-emb ple)
step prod_tower_aux    $AR "${RECIPE[@]}" --pos-mode tower --aux-weight 0.5
step prod_tower        $AR "${RECIPE[@]}" --pos-mode tower
step prod_tower_pd_aux $AR "${RECIPE[@]}" --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5
scripts/pack_results.sh production ${L}_b_hist_ple_tower_aux0.5_s0 ${L}_b_hist_ple_tower_s0 ${L}_b_hist_ple_tower_pd0.3_aux0.5_s0
echo "[$(ts)] production done"
