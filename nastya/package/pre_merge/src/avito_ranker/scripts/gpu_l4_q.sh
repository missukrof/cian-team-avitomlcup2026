#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${GPU_Q_SEEDS:-0 1 2}"
W="${GPU_Q_WEIGHT:-0.02}"
REBUILD="${GPU_Q_REBUILD:-0}"
REUSE="${GPU_Q_REUSE_Y:-1}"
STOP="${GPU_Q_STOP_AFTER:-}"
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
$AR --config $C nn-train --help | grep -q -- "--nxt-weight" || { echo "nn-train has no --nxt-weight: unpack the stage-Q code"; fail=1; }
$AR --config $C nxt-build --help >/dev/null 2>&1 || { echo "no nxt-build command: unpack the stage-Q code"; fail=1; }
NIMP=$(.venv/bin/python -I -c "
import sys, yaml, pathlib
c = pathlib.Path(sys.argv[1]); raw = yaml.safe_load(c.read_text())
root = pathlib.Path(raw['paths']['data_root']); root = root if root.is_absolute() else (c.parent.parent / root).resolve()
print(len(list((root / 'train' / 'impressions').glob('*.parquet'))))" "$C" 2>&1)
[ "$NIMP" = 512 ] || { echo "train impressions: $NIMP parquet files, need all 512 (the next feed of a person is in any file)"; fail=1; }
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
.venv/bin/python -I -c "import sys; w = float(sys.argv[1]); sys.exit(0 if w > 0 else 1)" "$W" 2>/dev/null || { echo "GPU_Q_WEIGHT must be > 0, got '$W'"; fail=1; }
case $STOP in ''|Q0) ;; *) echo "GPU_Q_STOP_AFTER must be Q0, got '$STOP'"; fail=1 ;; esac
case $REUSE in 0|1) ;; *) echo "GPU_Q_REUSE_Y must be 0 or 1, got '$REUSE'"; fail=1 ;; esac
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage Q pre-check failed - nothing started"; exit 1; }
need_free_gb "${GPU_Q_MIN_FREE_GB:-3}" || exit 1
mkdir -p logs; : > logs/q_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/q_decisions.txt; }
decide "stage Q: nxt weight $W | seeds $SEEDS | reuse stage-Y controls $REUSE | train impressions $NIMP files | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

next_ok() {
  .venv/bin/python -I -c "
import sys, numpy as np
from avito_ranker.nn.distill import store_fingerprint
out = sys.argv[1]
with np.load(f'{out}/feeds_train.npz') as z:
    fp = store_fingerprint(z['feed_id'], z['offsets'], z['item_id'])
with np.load(f'{out}/next_train.npz') as z:
    sys.exit(0 if str(z['fingerprint']) == fp else 1)" "$OUT" 2>/dev/null
}
if [ "$REBUILD" != 1 ] && next_ok; then
  decide "Q0: next_train.npz present and aligned to feeds_train.npz - kept (GPU_Q_REBUILD=1 rebuilds)"
else
  step "q_nxt_build" $AR --config $C nxt-build || { decide "Q0 nxt-build failed - stop"; exit 1; }
  next_ok || { decide "Q0: next_train.npz missing or not aligned after the build - stop"; exit 1; }
fi
SAN=$(.venv/bin/python -I -c "
import json, sys
m = json.load(open(sys.argv[1]))
al = m['aligned'] / max(m['pairs'], 1)
print(f\"targets {m['with_target']:,} of {m['store_feeds']:,} feeds ({m['share_with_target']:.1%}), aligned {al:.1%} of {m['pairs']:,} pairs, \"
      f\"{m['mean_items']:.2f} items per target, {m['seconds']} s\")
sys.exit(0 if m['share_with_target'] >= 0.10 and al >= 0.80 and m['mean_items'] >= 2 else 1)" "$OUT/next_train.json" 2>&1)
san_rc=$?
decide "Q0: $SAN"
[ "$san_rc" -eq 0 ] || { decide "Q0 sanity FAILED (fewer than 10% of feeds with a target, alignment < 80% or < 2 items per target) - stop"; exit 1; }
[ "$STOP" = Q0 ] && { decide "stop after Q0 (GPU_Q_STOP_AFTER)"; zip -qj results_l4_q.zip "$OUT/next_train.json"; exit 0; }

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
qctrl() { echo "NN_Qt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
nxt() { echo "NN_Qt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_nxt${WT}_wa_s$1"; }
declare -A CT
for s in $SEEDS; do
  if [ "$REUSE" = 1 ] && [ -f "$OUT/$(yctrl "$s")_last_val.parquet" ] && [ -f "$OUT/$(yctrl "$s")_last_test.parquet" ]; then
    CT[$s]=$(yctrl "$s"); decide "Q1 seed $s: control = the stage-Y control $(yctrl "$s") (same recipe, no head)"
  else
    CT[$s]=$(qctrl "$s"); run "q_ctrl_s$s" "$(qctrl "$s")" "$s" --label NN_Qt4_ep4 --epochs 4
  fi
  run "q_nxt_s$s" "$(nxt "$s")" "$s" --label NN_Qt4_ep4 --epochs 4 --nxt-weight "$W"
done
tr=(); ct=(); n_seeds=0
for s in $SEEDS; do
  n_seeds=$((n_seeds + 1))
  [ -f "$OUT/$(nxt "$s")_last_val.parquet" ] && [ -f "$OUT/${CT[$s]}_last_val.parquet" ] \
    && { tr+=(--treat "$(nxt "$s")_last"); ct+=(--control "${CT[$s]}_last"); }
done
if [ ${#tr[@]} -gt 0 ]; then
  $AR --config $C nn-gate --name Q1 --halves B "${tr[@]}" "${ct[@]}" --min-gain 0.0004 | tee -a logs/q_decisions.txt
  gate_rc=${PIPESTATUS[0]}
  decide "gate Q1 exit $gate_rc (0 pass, 1 fail, 2 files missing; information only - the laptop probe stage_q_probe.py decides; pairs $(( ${#tr[@]} / 2 )) of $n_seeds)"
else
  decide "gate Q1: no complete pair - nothing to compare"
fi
scripts/pack_results.sh l4_q "${stems[@]}"
zip -qj results_l4_q.zip "$OUT/next_train.json" logs/q_decisions.txt 2>/dev/null
decide "stage Q done: ${#stems[@]} runs packed in results_l4_q.zip (reused stage-Y controls stay in results_l4_y.zip)"
