#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; A=artifacts_v1_full_neg40
RUNS="${GPU_HIST_RUNS:-h128}"
for f in feeds_train feeds_val feeds_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run the dataset stage first"; exit 1; }
done
[ -f "$OUT/teacher_n22rel_train.npy" ] || { echo "no teacher n22rel on train: run stage B first"; exit 1; }
$AR --config $C nn-hist --help | grep -q -- "--max-len" || { echo "nn-hist has no --max-len: unpack the current code first"; exit 1; }
REC=(--label NN_BNEG40t4_ep4 --seed 0 --num-emb ple --history --epochs 4 --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5
     --ema-decay 0.9995 --teacher n22rel --kd-weight 0.5)
stems=(NN_BNEG40t4_ep4_b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_s0)
for r in $RUNS; do
  case $r in
    h128) L=128; disk=12 ;;
    h256) L=256; disk=24 ;;
    *) echo "unknown run $r"; continue ;;
  esac
  ok=1
  for s in train val test; do
    if ! npz_ok "$OUT/hist_${s}_l$L.npz"; then
      need_free_gb $disk || { ok=0; break; }
      step "hist_${s}_l$L" $AR --config $C nn-hist --split $s --from-artifacts $A --max-len $L || { ok=0; break; }
    fi
  done
  [ $ok -eq 1 ] || { echo "[$(ts)] history stores l$L incomplete: $r skipped"; continue; }
  step "student_$r" $AR --config $C nn-train "${REC[@]}" --hist-suffix "_l$L"
  stems+=("NN_BNEG40t4_ep4_b_hist_l${L}_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_wa_s0")
done
scripts/pack_results.sh l4_history "${stems[@]}"
echo "[$(ts)] stage I (history window) done"
