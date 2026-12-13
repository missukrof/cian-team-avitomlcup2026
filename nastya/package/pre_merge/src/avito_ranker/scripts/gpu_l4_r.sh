#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
TAU="${GPU_R_TAU:-7}"
CUT="${GPU_R_CUT:-20710}"
SEEDS="${GPU_R_SEEDS:-0 1}"
FULL="${GPU_R_FULL:-gate}"
FULL_CTRL="${GPU_R_FULL_CTRL:-1}"
PT=tower_pd0.3_aux0.5
BASE="b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv"
MCTRL=NN_Mt4_ep4_${BASE}_wa

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
done
for b in sp st cv; do for s in train val test; do
  npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz (block $b; stages K / M)"; fail=1; }
done; done
[ -f "$OUT/teacher_k3cv_train.npy" ] || { echo "no $OUT/teacher_k3cv_train.npy (stage M teacher; rebuild: gpu_l4_m.sh M0)"; fail=1; }
TAG=$(.venv/bin/python -I -c "import sys; t = float(sys.argv[1]); assert 0 < t <= 60; print(f'{t:g}')" "$TAU" 2>/dev/null) \
  || { echo "GPU_R_TAU must be a number in (0, 60] (days), got '$TAU'"; fail=1; }
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
case $FULL in gate|always|never) ;; *) echo "GPU_R_FULL must be gate, always or never, got '$FULL'"; fail=1 ;; esac
case $FULL_CTRL in 0|1) ;; *) echo "GPU_R_FULL_CTRL must be 0 or 1, got '$FULL_CTRL'"; fail=1 ;; esac
$AR --config $C nn-train --help | grep -q -- "--train-cut-day" || { echo "nn-train has no --train-cut-day: unpack the stage-R code"; fail=1; }
$AR --config $C nn-train --help | grep -q -- "--recency-tau" || { echo "nn-train has no --recency-tau"; fail=1; }
CUTINFO=$(.venv/bin/python -I -c "
import sys, numpy as np
with np.load(sys.argv[1]) as z: d = z['day']
c = int(sys.argv[2]); k = d <= c
0 < k.sum() < len(d) or sys.exit(f'the cut keeps {int(k.sum()):,} of {len(d):,} train feeds (days {int(d.min())}..{int(d.max())}): nothing or everything')
print(f'{int(k.sum()):,} of {len(d):,} train feeds ({k.mean():.1%}), days {int(d.min())}..{int(d.max())}, cut keeps <= {c}')
" "$OUT/feeds_train.npz" "$CUT" 2>&1) || { echo "GPU_R_CUT=$CUT: $CUTINFO"; fail=1; }
for s in $SEEDS; do
  [ -f "$OUT/${MCTRL}_s${s}_last_val.parquet" ] || echo "note: no stored B pair ${MCTRL}_s${s}_last_val.parquet here - the side comparison of phase 2 is skipped for it (the laptop has it)"
done
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage R pre-check failed - nothing started"; exit 1; }
need_free_gb 5 || exit 1
mkdir -p logs; : > logs/r_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/r_decisions.txt; }
decide "stage R: tau $TAG | cut $CUT: $CUTINFO | seeds $SEEDS | phase 2 $FULL (full control: $FULL_CTRL) | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
RECIPE=(--epochs 4 --num-emb ple "${POS[@]}" --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv)
stems=()
run() {
  local name=$1 stem=$2 s=$3; shift 3
  if step "$name" $AR --config $C nn-train --label NN_Rt4_ep4 --seed "$s" "${RECIPE[@]}" "$@"; then
    if [ -f "$OUT/${stem}_last_val.parquet" ]; then stems+=("$stem"); else decide "WARNING: $name finished without ${stem}_last_val.parquet"; fi
  else
    decide "WARNING: $name failed (see >>> / <<< above)"
  fi
}
cut_ctrl() { echo "NN_Rt4_ep4_${BASE}_cut${CUT}_wa_s$1"; }
cut_rec()  { echo "NN_Rt4_ep4_${BASE}_rec${TAG}_cut${CUT}_wa_s$1"; }
full_rec() { echo "NN_Rt4_ep4_${BASE}_rec${TAG}_wa_s$1"; }
full_ctrl() { echo "NN_Rt4_ep4_${BASE}_wa_s$1"; }

for s in $SEEDS; do
  run "r_cut_ctrl_s$s" "$(cut_ctrl "$s")" "$s" --train-cut-day "$CUT" --skip-test
  run "r_cut_rec${TAG}_s$s" "$(cut_rec "$s")" "$s" --train-cut-day "$CUT" --skip-test --recency-tau "$TAU"
done

tr=(); ct=(); n_seeds=0
for s in $SEEDS; do
  n_seeds=$((n_seeds + 1))
  [ -f "$OUT/$(cut_rec "$s")_last_val.parquet" ] && [ -f "$OUT/$(cut_ctrl "$s")_last_val.parquet" ] \
    && { tr+=(--treat "$(cut_rec "$s")_last"); ct+=(--control "$(cut_ctrl "$s")_last"); }
done
gate_rc=2
if [ ${#tr[@]} -gt 0 ]; then
  $AR --config $C nn-gate --name R_cut --halves both "${tr[@]}" "${ct[@]}" --min-gain 0.0003 | tee -a logs/r_decisions.txt
  gate_rc=${PIPESTATUS[0]}
fi
pairs=$(( ${#tr[@]} / 2 ))
if [ "$gate_rc" -eq 0 ] && [ "$pairs" -lt "$n_seeds" ]; then
  decide "gate R_cut passed on $pairs of $n_seeds seeds only - counted as FAIL (every seed must be paired)"; gate_rc=1
fi
case $FULL in
  always) go=1; decide "phase 2: GPU_R_FULL=always (gate exit $gate_rc)" ;;
  never)  go=0; decide "phase 2: GPU_R_FULL=never (gate exit $gate_rc)" ;;
  *)      if [ "$gate_rc" -eq 0 ]; then go=1; decide "gate R_cut PASS -> phase 2 (full-train rec students)"
          else go=0; decide "gate R_cut exit $gate_rc (1 = fail, 2 = files missing) -> no phase 2; stage R ends with the cut pair"; fi ;;
esac

if [ "$go" -eq 1 ]; then
  first=${SEEDS%% *}
  [ "$FULL_CTRL" -eq 1 ] && run "r_full_ctrl_s$first" "$(full_ctrl "$first")" "$first"
  for s in $SEEDS; do
    run "r_full_rec${TAG}_s$s" "$(full_rec "$s")" "$s" --recency-tau "$TAU"
  done
  tr=(); ct=()
  for s in $SEEDS; do
    [ -f "$OUT/$(full_rec "$s")_last_val.parquet" ] && [ -f "$OUT/${MCTRL}_s${s}_last_val.parquet" ] \
      && { tr+=(--treat "$(full_rec "$s")_last"); ct+=(--control "${MCTRL}_s${s}_last"); }
  done
  [ ${#tr[@]} -gt 0 ] && $AR --config $C nn-gate --name R_full_vs_storedB --halves B "${tr[@]}" "${ct[@]}" --min-gain 0 | tee -a logs/r_decisions.txt
  if [ "$FULL_CTRL" -eq 1 ] && [ -f "$OUT/$(full_ctrl "$first")_last_val.parquet" ] && [ -f "$OUT/$(full_rec "$first")_last_val.parquet" ]; then
    $AR --config $C nn-gate --name R_full_same_session --halves B --treat "$(full_rec "$first")_last" --control "$(full_ctrl "$first")_last" \
        --min-gain 0 | tee -a logs/r_decisions.txt
  fi
fi
scripts/pack_results.sh l4_r "${stems[@]}"
decide "stage R done: ${#stems[@]} runs packed"
