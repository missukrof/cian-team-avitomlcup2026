#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
RUNS="${GPU_FINAL_RUNS:-nw kdw2 f6ple f6lin0 f6lin1}"
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run the dataset stage first"; exit 1; }
done
[ -f "$OUT/teacher_n22rel_train.npy" ] || { echo "no teacher n22rel on train: run stage B first"; exit 1; }
$AR --config $C nn-train --help | grep -q -- "--kd-within" || { echo "nn-train has no --kd-within: unpack the current code first"; exit 1; }
need_free_gb 3 || exit 1
KDR=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995 --teacher n22rel --kd-weight 0.5)
stems=(NN_BNEG40t4_ep4_b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_s0)
for r in $RUNS; do
  case $r in
    nw) step "final_nw" $AR --config $C nn-train --label NN_BNEG40t4_ep4 --seed 0 --num-emb ple --epochs 4 "${KDR[@]}" --ndcg-weight
        stems+=(NN_BNEG40t4_ep4_b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_nw_wa_s0) ;;
    kdw2) step "final_kdw2" $AR --config $C nn-train --label NN_BNEG40t4_ep4 --seed 0 --num-emb ple --epochs 4 "${KDR[@]}" --kd-within 2
          stems+=(NN_BNEG40t4_ep4_b_hist_ple_tower_pd0.3_aux0.5_kd0.5w2_n22rel_wa_s0) ;;
    f8ple) step "final_f8ple" $AR --config $C nn-train --label NN_BNEG40t4_ep8 --seed 0 --num-emb ple --epochs 8 "${KDR[@]}"
           stems+=(NN_BNEG40t4_ep8_b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_wa_s0) ;;
    f6ple) step "final_f6ple" $AR --config $C nn-train --label NN_BNEG40t4_ep6 --seed 0 --num-emb ple --epochs 6 "${KDR[@]}"
           stems+=(NN_BNEG40t4_ep6_b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_wa_s0) ;;
    f6lin0) step "final_f6lin0" $AR --config $C nn-train --label NN_BNEG40t4_ep6 --seed 0 --epochs 6 "${KDR[@]}"
            stems+=(NN_BNEG40t4_ep6_b_hist_tower_pd0.3_aux0.5_kd0.5_n22rel_wa_s0) ;;
    f6lin1) step "final_f6lin1" $AR --config $C nn-train --label NN_BNEG40t4_ep6 --seed 1 --epochs 6 "${KDR[@]}"
            stems+=(NN_BNEG40t4_ep6_b_hist_tower_pd0.3_aux0.5_kd0.5_n22rel_wa_s1) ;;
    *) echo "unknown run $r" ;;
  esac
done
scripts/pack_results.sh l4_final "${stems[@]}"
echo "[$(ts)] stage J (final recipe) done"
