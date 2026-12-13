#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full.yaml
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  [ -f "artifacts_nn_full/$f.npz" ] || { echo "artifacts_nn_full/$f.npz missing: build the stores first (README, Full train on a GPU)"; exit 1; }
done
step bench   $AR --config $C nn-bench --steps 100 --batch-feeds 256 --amp on --prefetch 4 --num-emb linear --num-emb ple --num-emb plr
step ple_s0  $AR --config $C nn-train --label NN_BFULL_ep4 --history --epochs 4 --num-emb ple
step plr_s0  $AR --config $C nn-train --label NN_BFULL_ep4 --history --epochs 4 --num-emb plr
step lin_s1  $AR --config $C nn-train --label NN_BFULL_ep4 --history --epochs 4 --seed 1
step ple_s1  $AR --config $C nn-train --label NN_BFULL_ep4 --history --epochs 4 --num-emb ple --seed 1
scripts/pack_results.sh round2 NN_BFULL_ep4_b_hist_ple_s0 NN_BFULL_ep4_b_hist_plr_s0 NN_BFULL_ep4_b_hist_s1 NN_BFULL_ep4_b_hist_ple_s1
echo "[$(ts)] round 2 done"
