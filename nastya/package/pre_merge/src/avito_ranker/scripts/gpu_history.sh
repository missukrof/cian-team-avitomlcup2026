#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; A=artifacts_v1_full_neg40; OUT=artifacts_nn_full_neg40; L=NN_BNEG40_ep6
for f in feeds_train feeds_val feeds_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
declare -A FLAGS=(
  ["t1-3_p"]="--event-types 1 --event-types 3 --fill priority"
  ["t1-3"]="--event-types 1 --event-types 3"
  ["t1-3_s1_p"]="--event-types 1 --event-types 3 --event-sources 1 --fill priority"
)
RECIPE=(--config $C nn-train --label $L --history --epochs 6 --num-emb ple)
stems=()
for run in ${HIST_RUNS:-t1-3_p t1-3 t1-3_s1_p}; do
  [ -n "${FLAGS[$run]}" ] || { echo "unknown run $run (known: ${!FLAGS[*]})"; continue; }
  ok=1
  for s in train val test; do
    if [ -e "$OUT/hist_${s}_${run}.npz" ]; then echo "[$(ts)] hist_${s}_${run}: exists, kept"; continue; fi
    step hist_${s}_${run} $AR --config $C nn-hist --split $s --from-artifacts $A --suffix _${run} ${FLAGS[$run]} || { ok=0; break; }
  done
  [ $ok = 1 ] || { echo "[$(ts)] $run: store build failed, run skipped"; continue; }
  step train_${run} $AR "${RECIPE[@]}" --hist-suffix _${run} $HIST_TRAIN_ARGS && stems+=("${L}_b_hist_${run}_ple_s0")
done
[ ${#stems[@]} -gt 0 ] && scripts/pack_results.sh history "${stems[@]}"
echo "[$(ts)] history done"
