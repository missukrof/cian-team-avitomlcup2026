#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
RUNS="${GPU_P_RUNS:-nw pm dr}"
SEEDS="${GPU_P_SEEDS:-0 1}"
DROP="${GPU_P_DROP:-0.1}"
PT=tower_pd0.3_aux0.5
BASE="b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv"
CTRL=NN_Mt4_ep4_${BASE}_wa

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
done
for b in sp st cv; do for s in train val test; do
  npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz (block $b; stages K / M)"; fail=1; }
done; done
[ -f "$OUT/teacher_k3cv_train.npy" ] || { echo "no $OUT/teacher_k3cv_train.npy (stage M teacher; rebuild: gpu_l4_m.sh M0)"; fail=1; }
for v in $RUNS; do case $v in nw|pm|dr) ;; *) echo "unknown variant $v (nw pm dr)"; fail=1 ;; esac; done
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
.venv/bin/python -I -c "import sys; d = float(sys.argv[1]); sys.exit(0 if 0 < d < 0.5 else 1)" "$DROP" || { echo "GPU_P_DROP must be in (0, 0.5)"; fail=1; }
$AR --config $C nn-train --help | grep -q -- "--pos-marg" || { echo "nn-train has no --pos-marg: unpack the stage-P code"; fail=1; }
$AR --config $C nn-train --help | grep -q -- "--drop-rate" || { echo "nn-train has no --drop-rate: unpack the stage-P code"; fail=1; }
for s in $SEEDS; do
  [ -f "$OUT/${CTRL}_s${s}_last_val.parquet" ] || echo "note: no control ${CTRL}_s${s}_last_val.parquet on the server - the gate below is skipped for it (the laptop has the control)"
done
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage P pre-check failed - nothing started"; exit 1; }
need_free_gb 5 || exit 1
mkdir -p logs; : > logs/p_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/p_decisions.txt; }
decide "stage P: variants $RUNS | seeds $SEEDS | drop rate $DROP | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

flags() { case $1 in nw) echo "--ndcg-weight" ;; pm) echo "--pos-marg" ;; dr) echo "--drop-rate $DROP" ;; esac; }
tag() { case $1 in nw) echo "_nw" ;; pm) echo "_pm" ;; dr) echo "_dr$(.venv/bin/python -I -c "import sys; print(f'{float(sys.argv[1]):g}')" "$DROP")" ;; esac; }
POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
stems=()
for s in $SEEDS; do
  for v in $RUNS; do
    stem="NN_Pt4_ep4_${BASE}$(tag "$v")_wa_s${s}"
    step "p_${v}_s${s}" $AR --config $C nn-train --label NN_Pt4_ep4 --seed "$s" --epochs 4 --num-emb ple "${POS[@]}" \
         --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv $(flags "$v") \
      && { [ -f "$OUT/${stem}_last_val.parquet" ] && stems+=("$stem") || decide "WARNING: $v s$s finished without ${stem}_last_val.parquet"; } \
      || decide "WARNING: $v s$s failed (see >>> / <<< above)"
  done
done

for v in $RUNS; do
  tr=(); ct=()
  for s in $SEEDS; do
    stem="NN_Pt4_ep4_${BASE}$(tag "$v")_wa_s${s}"
    [ -f "$OUT/${stem}_last_val.parquet" ] && [ -f "$OUT/${CTRL}_s${s}_last_val.parquet" ] && { tr+=(--treat "${stem}_last"); ct+=(--control "${CTRL}_s${s}_last"); }
  done
  [ ${#tr[@]} -gt 0 ] && $AR --config $C nn-gate --name "P_$v" --halves B "${tr[@]}" "${ct[@]}" --min-gain 0.0005 | tee -a logs/p_decisions.txt
done
scripts/pack_results.sh l4_p "${stems[@]}"
decide "stage P done: ${#stems[@]} runs packed"
