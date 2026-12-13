#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; L=NN_BNEG40_ep4
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
AVG=(--ema-decay 0.9995 --ema-decay 0.9999 --swa-start 0.5 --swa-start 0.75)
step wa_ple    $AR --config $C nn-train --label $L --history --epochs 4 --num-emb ple "${AVG[@]}"
step wa_linear $AR --config $C nn-train --label $L --history --epochs 4 "${AVG[@]}"
scripts/pack_results.sh weight_avg ${L}_b_hist_ple_wa_s0 ${L}_b_hist_wa_s0
echo "[$(ts)] weight averaging done"
