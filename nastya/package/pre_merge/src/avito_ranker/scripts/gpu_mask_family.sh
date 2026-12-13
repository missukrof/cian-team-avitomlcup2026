#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; L=NN_BNEG40_ep6
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
MASK='^(hist_cat|hist_et|emb_hist|emb_sess|sess|cat_recency|cat_longest_run|sim_recency)'
step mask_hist $AR --config $C nn-train --label $L --history --epochs 6 --num-emb ple --mask-features "$MASK"
scripts/pack_results.sh mask_family ${L}_b_hist_masked_ple_s0
echo "[$(ts)] mask family done"
