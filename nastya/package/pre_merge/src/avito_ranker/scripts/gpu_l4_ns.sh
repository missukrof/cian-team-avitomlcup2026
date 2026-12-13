#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; E4=NN_BNEG40_ep4_b_hist; E6=NN_BNEG40_ep6_b_hist
RUNS="${GPU_NS_RUNS:-G2 G4}"
BIG=(${GPU_NS_BIG:---layers 3})
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run the dataset stage first"; exit 1; }
done
$AR --config $C nn-train --help | grep -q -- "--transductive" || { echo "nn-train has no --transductive: unpack the current code first"; exit 1; }
for s in train val; do
  [ -f "$OUT/teacher_k6rel_$s.npy" ] || { echo "no teacher k6rel on $s: run gpu_l4_next.sh stage F first"; exit 1; }
done
need_free_gb 3 || exit 1
KDV=tower_pd0.3_aux0.5_kd0.5_n22rel
MEMBERS=()
for s in ${E4}_ple_${KDV}_s0 ${E4}_${KDV}_s0 ${E4}_${KDV}_s1 ${E4}_ple_${KDV}_s1 ${E4}_ple_${KDV}_s2 ${E6}_ple_${KDV}_s0; do
  [ -f "$OUT/$s.pt" ] || { echo "missing $OUT/$s.pt: a member of k6rel"; exit 1; }
  MEMBERS+=(--model "$OUT/$s.pt")
done
if [ ! -f "$OUT/teacher_k6rel_test.npy" ]; then
  step teacher_k6_test $AR --config $C nn-teacher --name k6rel --target relevance "${MEMBERS[@]}" --split test || exit 1
fi
REC=(--history --epochs 4 --num-emb ple --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995 --teacher k6rel --kd-weight 0.5 --seed 0 --u-batch-feeds 32)
for r in $RUNS; do
  case $r in
    G1) step ns_G1 $AR --config $C nn-train --label NN_BNEG40t4g2_ep4 "${REC[@]}" --transductive test ;;
    G2) step ns_G2 $AR --config $C nn-train --label NN_BNEG40t4g2_ep4 "${REC[@]}" --transductive val --transductive test ;;
    G3) step ns_G3 $AR --config $C nn-train --label NN_BNEG40t4g2_ep4 "${REC[@]}" --transductive val --transductive test --hist-drop 0.1 ;;
    G4) step ns_G4 $AR --config $C nn-train --label NN_BNEG40t4g2big_ep4 "${REC[@]}" "${BIG[@]}" --transductive val --transductive test ;;
    *) echo "unknown run $r" ;;
  esac
done
V=b_hist_ple_tower_pd0.3_aux0.5_kd0.5_k6rel
scripts/pack_results.sh l4_ns NN_BNEG40t4g2_ep4_${V}_ns0.5tb32_wa_s0 NN_BNEG40t4g2_ep4_${V}_ns0.5vtb32_wa_s0 NN_BNEG40t4g2_ep4_${V}_ns0.5vtb32_hd0.1_wa_s0 \
  NN_BNEG40t4g2big_ep4_${V}_ns0.5vtb32_wa_s0
echo "[$(ts)] stage G (noisy student) done"
