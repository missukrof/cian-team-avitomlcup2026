#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; L=NN_BNEG40_ep4
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
S1=(--history --epochs 4 --num-emb ple --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5)
step s1_mhm_s0 $AR --config $C nn-train --label $L --seed 0 "${S1[@]}" --mhm-weight 0.2
step s1_mhm_s1 $AR --config $C nn-train --label $L --seed 1 "${S1[@]}" --mhm-weight 0.2
scripts/pack_results.sh s1_mhm ${L}_b_hist_ple_tower_pd0.3_aux0.5_mhm0.2_s0 ${L}_b_hist_ple_tower_pd0.3_aux0.5_mhm0.2_s1
echo "[$(ts)] S1 + MHM done"
