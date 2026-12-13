#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${GPU_S_SEEDS:-0 1 2}"
ARMS="${GPU_S_ARMS:-c ci}"
LV="${GPU_S_LEVELS:-4}"
DIM="${GPU_S_DIM:-16}"
MC="${GPU_S_MIN_COUNT:-3}"
REBUILD="${GPU_S_REBUILD:-0}"
REUSE="${GPU_S_REUSE_CTRL:-1}"
STOP="${GPU_S_STOP_AFTER:-}"
DEV="${GPU_S_DEVICE:-cuda}"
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
$AR --config $C nn-train --help | grep -q -- "--sid-levels" || { echo "nn-train has no --sid-levels: unpack the stage-S code"; fail=1; }
$AR --config $C sid-build --help >/dev/null 2>&1 || { echo "no sid-build command: unpack the stage-S code"; fail=1; }
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
for a in $ARMS; do case $a in c|ci) ;; *) echo "bad arm $a (c = codes, ci = codes + item table)"; fail=1 ;; esac; done
case $LV in [1-8]) ;; *) echo "GPU_S_LEVELS must be 1..8, got '$LV'"; fail=1 ;; esac
case $STOP in ''|S0) ;; *) echo "GPU_S_STOP_AFTER must be S0, got '$STOP'"; fail=1 ;; esac
case $REUSE in 0|1) ;; *) echo "GPU_S_REUSE_CTRL must be 0 or 1, got '$REUSE'"; fail=1 ;; esac
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage S pre-check failed - nothing started"; exit 1; }
need_free_gb "${GPU_S_MIN_FREE_GB:-5}" || exit 1
mkdir -p logs; : > logs/s_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/s_decisions.txt; }
decide "stage S: levels $LV dim $DIM min_count $MC | arms $ARMS | seeds $SEEDS | reuse Y/Q controls $REUSE | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

sid_ok() {
  .venv/bin/python -I -c "
import sys, numpy as np
from avito_ranker.nn.distill import store_fingerprint
out, lv = sys.argv[1], int(sys.argv[2])
for s in ('train', 'val', 'test'):
    with np.load(f'{out}/feeds_{s}.npz') as z:
        fp = store_fingerprint(z['feed_id'], z['offsets'], z['item_id'])
    with np.load(f'{out}/sid_{s}.npz') as z:
        if str(z['fingerprint']) != fp or int(z['levels']) != lv:
            sys.exit(1)" "$OUT" "$LV" 2>/dev/null
}
if [ "$REBUILD" != 1 ] && sid_ok; then
  decide "S0: sid_{train,val,test}.npz present, aligned to the stores and with $LV levels - kept (GPU_S_REBUILD=1 rebuilds)"
else
  step "s_sid_build" $AR --config $C sid-build --levels "$LV" --k 256 --min-count "$MC" --sample 2000000 --iters 25 --seed 0 --device "$DEV" \
    || { decide "S0 sid-build failed - stop"; exit 1; }
  sid_ok || { decide "S0: sid files missing or not aligned after the build - stop"; exit 1; }
fi
SAN=$(.venv/bin/python -I -c "
import json, sys
m = json.load(open(sys.argv[1]))
tr, va = m['splits']['train'], m['splits']['val']
print(f\"codes {m['levels']} x {m['k']}: usage train {[round(u, 3) for u in tr['code_usage']]}, residual energy {m['residual_energy']}, \"
      f\"distinct tuples train {tr['distinct_tuples_of_rows']:,}; vocabulary {m['vocab']:,} items (>= {m['min_count']} rows): warm rows \"
      f\"train {tr['rows_with_item_index']:.1%}, val {va['rows_with_item_index']:.1%}, test {m['splits']['test']['rows_with_item_index']:.1%}; {m['seconds']} s\")
ok = min(tr['code_usage']) >= 0.9 and m['residual_energy'][-1] < 0.6 and tr['rows_with_item_index'] >= 0.4 \
     and va['rows_with_item_index'] >= 0.15 and tr['distinct_tuples_of_rows'] >= 100_000
sys.exit(0 if ok else 1)" "$OUT/sid.json" 2>&1)
san_rc=$?
decide "S0: $SAN"
[ "$san_rc" -eq 0 ] || { decide "S0 sanity FAILED (code usage < 90%, residual energy >= 0.6, vocabulary coverage train < 40% / val < 15%, or < 100 k tuples) - stop"; exit 1; }
[ "$STOP" = S0 ] && { decide "stop after S0 (GPU_S_STOP_AFTER)"; zip -qj results_l4_s.zip "$OUT/sid.json" logs/s_decisions.txt; exit 0; }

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
yctrl() { echo "NN_Yt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
qctrl() { echo "NN_Qt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
sctrl() { echo "NN_St4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
treat() { echo "NN_St4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_sid${LV}d${DIM}$([ "$2" = ci ] && echo i)_wa_s$1"; }
declare -A CT
for s in $SEEDS; do
  CT[$s]=""
  if [ "$REUSE" = 1 ]; then
    for c in "$(yctrl "$s")" "$(qctrl "$s")"; do
      [ -z "${CT[$s]}" ] && [ -f "$OUT/${c}_last_val.parquet" ] && [ -f "$OUT/${c}_last_test.parquet" ] && CT[$s]=$c
    done
  fi
  if [ -n "${CT[$s]}" ]; then
    decide "S1 seed $s: control = ${CT[$s]} (same recipe, no block; reused)"
  else
    CT[$s]=$(sctrl "$s"); run "s_ctrl_s$s" "$(sctrl "$s")" "$s" --label NN_St4_ep4 --epochs 4
  fi
  for a in $ARMS; do
    extra_args=(--sid-levels "$LV" --sid-dim "$DIM"); [ "$a" = ci ] && extra_args+=(--sid-items)
    run "s_${a}_s$s" "$(treat "$s" "$a")" "$s" --label NN_St4_ep4 --epochs 4 "${extra_args[@]}"
  done
done
for a in $ARMS; do
  tr=(); ct=(); n_seeds=0
  for s in $SEEDS; do
    n_seeds=$((n_seeds + 1))
    [ -f "$OUT/$(treat "$s" "$a")_last_val.parquet" ] && [ -f "$OUT/${CT[$s]}_last_val.parquet" ] \
      && { tr+=(--treat "$(treat "$s" "$a")_last"); ct+=(--control "${CT[$s]}_last"); }
  done
  if [ ${#tr[@]} -gt 0 ]; then
    $AR --config $C nn-gate --name "S1_$a" --halves B "${tr[@]}" "${ct[@]}" --min-gain 0.0004 | tee -a logs/s_decisions.txt
    gate_rc=${PIPESTATUS[0]}
    decide "gate S1 arm $a exit $gate_rc (0 pass, 1 fail, 2 files missing; information only - the laptop probe stage_s_probe.py decides; pairs $(( ${#tr[@]} / 2 )) of $n_seeds)"
  else
    decide "gate S1 arm $a: no complete pair - nothing to compare"
  fi
done
scripts/pack_results.sh l4_s "${stems[@]}"
zip -qj results_l4_s.zip "$OUT/sid.json" logs/s_decisions.txt 2>/dev/null
decide "stage S done: ${#stems[@]} runs packed in results_l4_s.zip (reused Y / Q controls stay in their own zips)"
