#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
[ -f "$OUT/teacher_n22rel_train.npy" ] && [ -f "$OUT/teacher_n22rel_train.json" ] \
  || { echo "no teacher n22rel on train: run scripts/gpu_s1_distill.sh first"; exit 1; }
grep -q '"target": "relevance"' "$OUT/teacher_n22rel_train.json" || { echo "teacher n22rel is not a relevance teacher"; exit 1; }
need_free_gb 2 || exit 1
KD=(--history --num-emb ple --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --teacher n22rel)
step kd_ple_s1 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 --seed 1 "${KD[@]}" --kd-weight 0.5
step kd_ple_s2 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 --seed 2 "${KD[@]}" --kd-weight 0.5
step kd_ple_ep6_s0 $AR --config $C nn-train --label NN_BNEG40_ep6 --epochs 6 --seed 0 "${KD[@]}" --kd-weight 0.5
step kd0.8_ple_s0 $AR --config $C nn-train --label NN_BNEG40_ep4 --epochs 4 --seed 0 "${KD[@]}" --kd-weight 0.8
V=b_hist_ple_tower_pd0.3_aux0.5
scripts/pack_results.sh s1_kd_more NN_BNEG40_ep4_${V}_kd0.5_n22rel_s1 NN_BNEG40_ep4_${V}_kd0.5_n22rel_s2 \
  NN_BNEG40_ep6_${V}_kd0.5_n22rel_s0 NN_BNEG40_ep4_${V}_kd0.8_n22rel_s0
echo "[$(ts)] more KD students done"
