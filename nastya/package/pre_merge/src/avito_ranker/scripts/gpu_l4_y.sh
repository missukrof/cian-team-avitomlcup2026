#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${GPU_Y_SEEDS:-0 1 2}"
W="${GPU_Y_WEIGHT:-0.5}"
REBUILD="${GPU_Y_REBUILD:-0}"
STOP="${GPU_Y_STOP_AFTER:-}"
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
$AR --config $C nn-train --help | grep -q -- "--fate-weight" || { echo "nn-train has no --fate-weight: unpack the stage-Y code"; fail=1; }
$AR --config $C fate-build --help >/dev/null 2>&1 || { echo "no fate-build command: unpack the stage-Y code"; fail=1; }
NIMP=$(.venv/bin/python -I -c "
import sys, yaml, pathlib
c = pathlib.Path(sys.argv[1]); raw = yaml.safe_load(c.read_text())
root = pathlib.Path(raw['paths']['data_root']); root = root if root.is_absolute() else (c.parent.parent / root).resolve()
print(len(list((root / 'train' / 'impressions').glob('*.parquet'))))" "$C" 2>&1)
[ "$NIMP" = 512 ] || { echo "train impressions: $NIMP parquet files, need all 512 (an item's future is in any file)"; fail=1; }
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
.venv/bin/python -I -c "import sys; w = float(sys.argv[1]); sys.exit(0 if w > 0 else 1)" "$W" 2>/dev/null || { echo "GPU_Y_WEIGHT must be > 0, got '$W'"; fail=1; }
case $STOP in ''|Y0) ;; *) echo "GPU_Y_STOP_AFTER must be Y0, got '$STOP'"; fail=1 ;; esac
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage Y pre-check failed - nothing started"; exit 1; }
need_free_gb 5 || exit 1
mkdir -p logs; : > logs/y_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/y_decisions.txt; }
decide "stage Y: fate weight $W | seeds $SEEDS | train impressions $NIMP files | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

fate_ok() {
  .venv/bin/python -I -c "
import sys, numpy as np
from avito_ranker.nn.distill import store_fingerprint
out = sys.argv[1]
with np.load(f'{out}/feeds_train.npz') as z:
    fp = store_fingerprint(z['feed_id'], z['offsets'], z['item_id'])
with np.load(f'{out}/fate_train.npz') as z:
    sys.exit(0 if str(z['fingerprint']) == fp else 1)" "$OUT" 2>/dev/null
}
if [ "$REBUILD" != 1 ] && fate_ok; then
  decide "Y0: fate_train.npz present and aligned to feeds_train.npz - kept (GPU_Y_REBUILD=1 rebuilds)"
else
  step "y_fate_build" $AR --config $C fate-build || { decide "Y0 fate-build failed - stop"; exit 1; }
  fate_ok || { decide "Y0: fate_train.npz missing or not aligned after the build - stop"; exit 1; }
fi
SAN=$(.venv/bin/python -I -c "
import json, sys
m = json.load(open(sys.argv[1]))
bad, parts = [], []
for k, v in m['summary'].items():
    parts.append(f\"{k} labelled {v['observed']:.1%} mean {v['mean']:.3f}\" + (f\" ctr alive/not {v['ctr_alive_dead'][0]:.4f}/{v['ctr_alive_dead'][1]:.4f}\" if v.get('ctr_alive_dead') else ''))
    if k.startswith('alive') and not (v['observed'] >= 0.35 and 0.10 <= v['mean'] <= 0.90):
        bad.append(k)
print(' | '.join(parts) + f\" | {m['rows']:,} rows, index {m['index_impressions']:,} impressions, {m['seconds']} s\")
sys.exit(1 if bad else 0)" "$OUT/fate_train.json" 2>&1)
san_rc=$?
decide "Y0: $SAN"
[ "$san_rc" -eq 0 ] || { decide "Y0 sanity FAILED (an alive channel is near-constant or barely labelled) - stop"; exit 1; }
[ "$STOP" = Y0 ] && { decide "stop after Y0 (GPU_Y_STOP_AFTER)"; zip -qj results_l4_y.zip "$OUT/fate_train.json"; exit 0; }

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
ctrl() { echo "NN_Yt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
fate() { echo "NN_Yt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_fate${WT}_wa_s$1"; }
for s in $SEEDS; do
  run "y_ctrl_s$s" "$(ctrl "$s")" "$s" --label NN_Yt4_ep4 --epochs 4
  run "y_fate_s$s" "$(fate "$s")" "$s" --label NN_Yt4_ep4 --epochs 4 --fate-weight "$W"
done
tr=(); ct=(); n_seeds=0
for s in $SEEDS; do
  n_seeds=$((n_seeds + 1))
  [ -f "$OUT/$(fate "$s")_last_val.parquet" ] && [ -f "$OUT/$(ctrl "$s")_last_val.parquet" ] \
    && { tr+=(--treat "$(fate "$s")_last"); ct+=(--control "$(ctrl "$s")_last"); }
done
if [ ${#tr[@]} -gt 0 ]; then
  $AR --config $C nn-gate --name Y1 --halves B "${tr[@]}" "${ct[@]}" --min-gain 0.0004 | tee -a logs/y_decisions.txt
  gate_rc=${PIPESTATUS[0]}
  decide "gate Y1 exit $gate_rc (0 pass, 1 fail, 2 files missing; information only - the laptop probe stage_y_probe.py decides; pairs $(( ${#tr[@]} / 2 )) of $n_seeds)"
else
  decide "gate Y1: no complete pair - nothing to compare"
fi
scripts/pack_results.sh l4_y "${stems[@]}"
zip -qj results_l4_y.zip "$OUT/fate_train.json" 2>/dev/null
decide "stage Y done: ${#stems[@]} runs packed in results_l4_y.zip"
