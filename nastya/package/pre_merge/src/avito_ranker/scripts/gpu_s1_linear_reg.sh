#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; V=b_hist_tower_pd0.3_aux0.5
grep -q "def fp32_out" avito_ranker/nn/ranker.py && grep -q -- "--weight-decay" avito_ranker/cli.py \
  || { echo "old code: unzip the current avito-ranker-code.zip first"; exit 1; }
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
need_free_gb 3 || exit 1
for s in 0 1; do
  b=NN_BNEG40_ep4_${V}_wa_s$s
  [ -f "$OUT/${b}_fp32_val.parquet" ] || step fp32_base_s$s $AR --config $C rescore --model "$OUT/$b.pt" --label "${b}_fp32"
done
S1LIN=(--history --epochs 4 --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5)
for s in 0 1; do
  step reg_do0.2_s$s $AR --config $C nn-train --label NN_BNEG40_ep4do0.2 --seed $s "${S1LIN[@]}" --dropout 0.2
  step reg_do0.3_s$s $AR --config $C nn-train --label NN_BNEG40_ep4do0.3 --seed $s "${S1LIN[@]}" --dropout 0.3
  step reg_wd0.05_s$s $AR --config $C nn-train --label NN_BNEG40_ep4 --seed $s "${S1LIN[@]}" --weight-decay 0.05
  step reg_d96_s$s $AR --config $C nn-train --label NN_BNEG40_ep4d96 --seed $s "${S1LIN[@]}" --d 96
  scripts/pack_results.sh s1_reg_s$s NN_BNEG40_ep4do0.2_${V}_s$s NN_BNEG40_ep4do0.3_${V}_s$s NN_BNEG40_ep4_${V}_wd0.05_s$s \
    NN_BNEG40_ep4d96_${V}_s$s NN_BNEG40_ep4_${V}_wa_s${s}_fp32
done
echo "[$(ts)] S1-linear regularisation done"
