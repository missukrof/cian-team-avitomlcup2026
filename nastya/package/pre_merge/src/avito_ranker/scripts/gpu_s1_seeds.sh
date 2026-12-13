#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
S1=(--history --num-emb ple --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5)
AVG=(--ema-decay 0.9995 --ema-decay 0.9999 --swa-start 0.5 --swa-start 0.75)
step s1_ep4_seed1 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 --seed 1 "${S1[@]}" "${AVG[@]}"
step s1_ep4_seed2 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 --seed 2 "${S1[@]}" "${AVG[@]}"
step s1_ep6_seed0 $AR --config $C nn-train --label NN_BNEG40_ep6 --epochs 6 --seed 0 "${S1[@]}" "${AVG[@]}"
V=b_hist_ple_tower_pd0.3_aux0.5_wa
scripts/pack_results.sh s1_seeds NN_BNEG40_ep4_${V}_s1 NN_BNEG40_ep4_${V}_s2 NN_BNEG40_ep6_${V}_s0
echo "[$(ts)] S1 seeds done"
