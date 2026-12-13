#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
RUNS="${GPU_TRICK_RUNS:-ht rec ff vcA vcB hnlow lam ps}"
BASE=NN_BNEG40t4_ep4_b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_s0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run the dataset stage first"; exit 1; }
done
[ -f "$OUT/teacher_n22rel_train.npy" ] || { echo "no teacher n22rel on train: run stage B first"; exit 1; }
[ -f "$OUT/${BASE}_val.parquet" ] || echo "note: the stage-B base $BASE is missing - the probe will pair with the A100 version"
$AR --config $C nn-train --help | grep -q -- "--hard-neg-weight" || { echo "nn-train has no --hard-neg-weight: unpack the current code first"; exit 1; }
need_free_gb 3 || exit 1
REC=(--label NN_BNEG40t4_ep4 --seed 0 --num-emb ple --history --epochs 4 --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5
     --ema-decay 0.9995 --teacher n22rel --kd-weight 0.5)
stems=("$BASE")
for r in $RUNS; do
  case $r in
    hn1) extra=(--hard-neg-weight 1); tag=hn1 ;;
    cl) extra=(--clean-lists); tag=cl ;;
    ps) extra=(--pos-sep); tag=ps ;;
    lam) extra=(--lambda-weight 0.5); tag=lam0.5 ;;
    ht) extra=(--hist-trunc 0.3); tag=ht0.3 ;;
    rec) extra=(--recency-tau 7); tag=rec7 ;;
    ff) extra=(--feed-focal 1); tag=ff1 ;;
    hnlow) extra=(--hard-neg-weight -0.5); tag=hn-0.5 ;;
    vcA) extra=(--val-clicks A --val-weight 1 --val-batch-feeds 2); tag=vcA1b2 ;;
    vcB) extra=(--val-clicks B --val-weight 1 --val-batch-feeds 2); tag=vcB1b2 ;;
    *) echo "unknown run $r"; continue ;;
  esac
  step "trick_$r" $AR --config $C nn-train "${REC[@]}" "${extra[@]}"
  stems+=("NN_BNEG40t4_ep4_b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_${tag}_wa_s0")
done
scripts/pack_results.sh l4_tricks "${stems[@]}"
echo "[$(ts)] stage H (training-signal variants) done"
