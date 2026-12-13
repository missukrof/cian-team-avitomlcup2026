#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
[ -f "$OUT/teacher_n22rel_train.npy" ] && [ -f "$OUT/teacher_n22rel_train.json" ] \
  || { echo "no teacher n22rel on train: run scripts/gpu_s1_distill.sh first"; exit 1; }
grep -q '"target": "relevance"' "$OUT/teacher_n22rel_train.json" || { echo "teacher n22rel is not a relevance teacher"; exit 1; }
$AR --config $C nn-train --help | grep -q -- "--kd-transform" || { echo "nn-train has no --kd-transform: unpack the current code first"; exit 1; }
need_free_gb 2 || exit 1
KD=(--history --num-emb ple --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --teacher n22rel --kd-weight 0.5 --seed 0
    --ema-decay 0.9995 --ema-decay 0.9999)
step kd_affine2_ple_s0 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 "${KD[@]}" --kd-transform affine --kd-margin 2
step kd_t2_ple_s0 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 "${KD[@]}" --kd-temp 2
step kd_d192_ple_ep6_s0 $AR --config $C nn-train --label NN_BNEG40_ep6d192 --epochs 6 --d 192 --lr 0.001 "${KD[@]}"
step kd_l3_ple_ep6_s0 $AR --config $C nn-train --label NN_BNEG40_ep6l3 --epochs 6 --layers 3 "${KD[@]}"
V=b_hist_ple_tower_pd0.3_aux0.5
scripts/pack_results.sh s1_recipe NN_BNEG40_ep4_${V}_kd0.5a2_n22rel_wa_s0 NN_BNEG40_ep4_${V}_kd0.5t2_n22rel_wa_s0 \
  NN_BNEG40_ep6d192_${V}_kd0.5_n22rel_wa_s0 NN_BNEG40_ep6l3_${V}_kd0.5_n22rel_wa_s0
echo "[$(ts)] student recipe done"
