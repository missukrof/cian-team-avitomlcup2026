#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
TEACHER="${GPU_FX2_TEACHER:-}"
PT=tower_pd0.3_aux0.5
fail=0
case $TEACHER in k3cv|k3cvfm) ;; *) echo "GPU_FX2_TEACHER must be k3cv (arm fx) or k3cvfm (arm fxt)"; fail=1 ;; esac
for s in train val test; do npz_ok "$OUT/xext_${s}_fm.npz" || { echo "missing $OUT/xext_${s}_fm.npz (stage FX0)"; fail=1; }; done
for b in sp st cv; do for s in train val test; do npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing $OUT/xext_${s}_${b}.npz"; fail=1; }; done; done
[ -z "$TEACHER" ] || [ -f "$OUT/teacher_${TEACHER}_train.npy" ] || { echo "no $OUT/teacher_${TEACHER}_train.npy"; fail=1; }
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage FX2 pre-check failed - nothing started"; exit 1; }
need_free_gb "${GPU_FX2_MIN_FREE_GB:-2}" || exit 1
mkdir -p logs; : > logs/fx2_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/fx2_decisions.txt; }
decide "stage FX2: ep6 trio with the fm block, teacher $TEACHER"
POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
stems=()
run() {
  local s=$1 num=$2 numarg=() numtag=""
  [ "$num" = ple ] && { numarg=(--num-emb ple); numtag=_ple; }
  local stem="NN_FXt4_ep6_b_hist_xsp-st-cv-fm${numtag}_${PT}_kd0.5_${TEACHER}_wa_s${s}"
  if step "fx2_${num}_s$s" $AR --config $C nn-train --label NN_FXt4_ep6 --seed "$s" --epochs 6 "${numarg[@]}" "${POS[@]}" \
       --teacher "$TEACHER" --kd-weight 0.5 --extra sp --extra st --extra cv --extra fm; then
    if [ -f "$OUT/${stem}_last_val.parquet" ]; then stems+=("$stem"); else decide "WARNING: fx2_${num}_s$s finished without ${stem}_last_val.parquet"; fi
  else
    decide "WARNING: fx2_${num}_s$s failed"
  fi
}
run 0 ple; run 0 linear; run 1 linear
scripts/pack_results.sh l4_fx2 "${stems[@]}"
zip -qj results_l4_fx2.zip logs/fx2_decisions.txt 2>/dev/null
decide "stage FX2 done: ${#stems[@]} of 3 runs packed in results_l4_fx2.zip"
