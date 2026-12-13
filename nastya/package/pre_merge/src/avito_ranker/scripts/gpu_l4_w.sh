#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${GPU_W_SEEDS:-0 1 2}"
W="${GPU_W_WEIGHT:-0.2}"
EVERY="${GPU_W_EXTRA_EVERY:-4}"
REUSE="${GPU_W_REUSE_Y:-1}"
SEEDS2P="${GPU_W_2P_SEEDS-0 1}"
OFF="${GPU_W_OFF_FRAC:-0.25}"
PT=tower_pd0.3_aux0.5
BASE_X="b_hist_xsp-st-cv"

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
done
for b in sp st cv; do for s in train val test; do
  npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz (block $b; stages K / M)"; fail=1; }
done; done
[ -f "$OUT/teacher_k3cv_train.npy" ] || { echo "no $OUT/teacher_k3cv_train.npy (stage M teacher; rebuild: gpu_l4_m.sh M0)"; fail=1; }
$AR --config $C nn-train --help | grep -q -- "--rc-weight" || { echo "nn-train has no --rc-weight: unpack the stage-W code"; fail=1; }
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
.venv/bin/python -I -c "import sys; w = float(sys.argv[1]); sys.exit(0 if w > 0 else 1)" "$W" 2>/dev/null || { echo "GPU_W_WEIGHT must be > 0, got '$W'"; fail=1; }
case $EVERY in [1-9]|[1-9][0-9]) ;; *) echo "GPU_W_EXTRA_EVERY must be 1..99, got '$EVERY'"; fail=1 ;; esac
case $REUSE in 0|1) ;; *) echo "GPU_W_REUSE_Y must be 0 or 1, got '$REUSE'"; fail=1 ;; esac
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage W pre-check failed - nothing started"; exit 1; }
need_free_gb "${GPU_W_MIN_FREE_GB:-2}" || exit 1
mkdir -p logs; : > logs/w_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/w_decisions.txt; }
decide "stage W: rc weight $W, val histories every $EVERY steps | seeds $SEEDS | reuse stage-Y controls $REUSE | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
RECIPE=(--num-emb ple "${POS[@]}" --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv)
stems=()
run() {
  local name=$1 stem=$2 s=$3; shift 3
  if step "$name" $AR --config $C nn-train --seed "$s" "${RECIPE[@]}" "$@"; then
    if [ -f "$OUT/${stem}_last_val.parquet" ]; then stems+=("$stem"); else decide "WARNING: $name finished without ${stem}_last_val.parquet"; fi
  else
    decide "WARNING: $name failed (see >>> / <<< above)"
  fi
}
WT=$(.venv/bin/python -I -c "import sys; print(f'{float(sys.argv[1]):g}')" "$W")
yctrl() { echo "NN_Yt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
wctrl() { echo "NN_Wt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
treat() { echo "NN_Wt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_rc${WT}v_wa_s$1"; }
OFFT=$(.venv/bin/python -I -c "import sys; print(f'{float(sys.argv[1]):g}')" "$OFF")
treat2p() { echo "NN_Wt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_rc${WT}vo${OFFT}_wa_s$1"; }
declare -A CT
for s in $SEEDS; do
  if [ "$REUSE" = 1 ] && [ -f "$OUT/$(yctrl "$s")_last_val.parquet" ] && [ -f "$OUT/$(yctrl "$s")_last_test.parquet" ]; then
    CT[$s]=$(yctrl "$s"); decide "W1 seed $s: control = the stage-Y control $(yctrl "$s") (same recipe, no objective)"
  else
    CT[$s]=$(wctrl "$s"); run "w_ctrl_s$s" "$(wctrl "$s")" "$s" --label NN_Wt4_ep4 --epochs 4
  fi
  run "w_rc_s$s" "$(treat "$s")" "$s" --label NN_Wt4_ep4 --epochs 4 --rc-weight "$W" --rc-extra-every "$EVERY"
done
for s in $SEEDS2P; do
  run "w_rc2p_s$s" "$(treat2p "$s")" "$s" --label NN_Wt4_ep4 --epochs 4 --rc-weight "$W" --rc-extra-every "$EVERY" --rc-off-frac "$OFF"
done
tr=(); ct=(); n_seeds=0
for s in $SEEDS; do
  n_seeds=$((n_seeds + 1))
  [ -f "$OUT/$(treat "$s")_last_val.parquet" ] && [ -f "$OUT/${CT[$s]}_last_val.parquet" ] \
    && { tr+=(--treat "$(treat "$s")_last"); ct+=(--control "${CT[$s]}_last"); }
done
if [ ${#tr[@]} -gt 0 ]; then
  $AR --config $C nn-gate --name W1 --halves B "${tr[@]}" "${ct[@]}" --min-gain 0.0004 | tee -a logs/w_decisions.txt
  gate_rc=${PIPESTATUS[0]}
  decide "gate W1 exit $gate_rc (0 pass, 1 fail, 2 files missing; information only - the laptop probe stage_w_probe.py decides; pairs $(( ${#tr[@]} / 2 )) of $n_seeds)"
else
  decide "gate W1: no complete pair - nothing to compare"
fi
t2=(); c2=()
for s in $SEEDS2P; do
  [ -f "$OUT/$(treat2p "$s")_last_val.parquet" ] && [ -f "$OUT/$(treat "$s")_last_val.parquet" ] \
    && { t2+=(--treat "$(treat2p "$s")_last"); c2+=(--control "$(treat "$s")_last"); }
done
if [ ${#t2[@]} -gt 0 ]; then
  $AR --config $C nn-gate --name W2 --halves B "${t2[@]}" "${c2[@]}" --min-gain 0.0005 | tee -a logs/w_decisions.txt
  decide "gate W2 (two-phase vs plain W) exit ${PIPESTATUS[0]} - information only; stage_w_probe.py R5 decides"
fi
scripts/pack_results.sh l4_w "${stems[@]}"
zip -qj results_l4_w.zip logs/w_decisions.txt 2>/dev/null
decide "stage W done: ${#stems[@]} runs packed in results_l4_w.zip (reused stage-Y controls stay in results_l4_y.zip)"
