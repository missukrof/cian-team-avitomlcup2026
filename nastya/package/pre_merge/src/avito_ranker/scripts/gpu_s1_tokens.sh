#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; L=NN_BNEG40_ep4
grep -q '"tokens"' avito_ranker/nn/numeric.py || { echo "old code: unzip the current avito-ranker-code.zip first"; exit 1; }
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
step bench_tokens $AR --config $C nn-bench --history --num-emb ple --num-emb tokens --batch-feeds 256 --amp on --prefetch 4 --steps 100
S1=(--history --epochs 4 --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5)
step s1_tokens_s0 $AR --config $C nn-train --label $L --seed 0 --num-emb tokens "${S1[@]}"
step s1_tokens_s1 $AR --config $C nn-train --label $L --seed 1 --num-emb tokens "${S1[@]}"
scripts/pack_results.sh s1_tokens ${L}_b_hist_tokens_tower_pd0.3_aux0.5_s0 ${L}_b_hist_tokens_tower_pd0.3_aux0.5_s1
echo "[$(ts)] S1 + tokens done"
