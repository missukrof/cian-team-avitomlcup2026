#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; L=NN_BNEG40_ep4
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
TOWER=(--history --epochs 4 --pos-mode tower --pos-dropout 0.3)
AVG=(--ema-decay 0.9995 --ema-decay 0.9999 --swa-start 0.5 --swa-start 0.75)

step s1_linear_s0 $AR --config $C nn-train --label $L --seed 0 "${TOWER[@]}" --aux-weight 0.5 "${AVG[@]}"
step s1_linear_s1 $AR --config $C nn-train --label $L --seed 1 "${TOWER[@]}" --aux-weight 0.5 "${AVG[@]}"
scripts/pack_results.sh s1_linear ${L}_b_hist_tower_pd0.3_aux0.5_wa_s0 ${L}_b_hist_tower_pd0.3_aux0.5_wa_s1

step s1_head_w1     $AR --config $C nn-train --label $L --seed 0 --num-emb ple "${TOWER[@]}" --aux-weight 1.0 "${AVG[@]}"
step s1_head_d60    $AR --config $C nn-train --label $L --seed 0 --num-emb ple "${TOWER[@]}" --aux-weight 0.5 --aux-depth 60 "${AVG[@]}"
step s1_head_w1_d60 $AR --config $C nn-train --label $L --seed 0 --num-emb ple "${TOWER[@]}" --aux-weight 1.0 --aux-depth 60 "${AVG[@]}"
scripts/pack_results.sh s1_head ${L}_b_hist_ple_tower_pd0.3_aux1_wa_s0 ${L}_b_hist_ple_tower_pd0.3_aux0.5d60_wa_s0 \
  ${L}_b_hist_ple_tower_pd0.3_aux1d60_wa_s0
echo "[$(ts)] S1 linear + head grid done"
