#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${GPU_V_SEEDS:-0 1}"
FULL="${GPU_V_FULL:-gate}"
PASSES="${GPU_V_PASSES:-24}"
CV_DAYS="${GPU_V_CV_DAYS:-20708,20709,20710,20713,20714,20715}"
CV_LAG="${GPU_V_CV_LAG:-5}"
REBUILD="${GPU_V_REBUILD:-0}"
STOP="${GPU_V_STOP_AFTER:-}"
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
$AR --config $C nn-train --help | grep -q -- "--cv-bias" || { echo "nn-train has no --cv-bias: unpack the stage-V code"; fail=1; }
$AR --config $C cvb-build --help >/dev/null 2>&1 || { echo "no cvb-build command: unpack the stage-V code"; fail=1; }
HCHK=$(.venv/bin/python -I -c "
import json, sys, pathlib
out = pathlib.Path(sys.argv[1]); lens = set()
for s in ('train', 'val', 'test'):
    p = out / f'hist_{s}.json'
    info = json.loads(p.read_text()) if p.exists() else {}
    info.get('filter') is None or sys.exit(f'hist_{s} has the event filter {info[\"filter\"]}')
    lens.add(info.get('max_len'))
len(lens) == 1 or sys.exit(f'history windows differ between splits: {lens}')
print(f'history window {lens.pop()}, no event filter')
" "$OUT" 2>&1) || { echo "history stores: $HCHK"; fail=1; }
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
case $FULL in gate|always|never) ;; *) echo "GPU_V_FULL must be gate, always or never, got '$FULL'"; fail=1 ;; esac
case $PASSES in ''|*[!0-9]*) echo "GPU_V_PASSES must be a positive integer, got '$PASSES'"; fail=1 ;; esac
case $CV_LAG in ''|*[!0-9]*) echo "GPU_V_CV_LAG must be a positive integer, got '$CV_LAG'"; fail=1 ;; esac
case $STOP in ''|V0|V1) ;; *) echo "GPU_V_STOP_AFTER must be V0 or V1, got '$STOP'"; fail=1 ;; esac
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage V pre-check failed - nothing started"; exit 1; }
need_free_gb 5 || exit 1
mkdir -p logs; : > logs/v_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/v_decisions.txt; }
decide "stage V: $HCHK | seeds $SEEDS | V2 $FULL | train pairs: days $CV_DAYS lag $CV_LAG passes $PASSES | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

cvb_ok() { npz_ok "$OUT/cvb_$1.npz" && [ -f "$OUT/cvb_$1.json" ]; }
for s in val test train; do
  if [ "$REBUILD" != 1 ] && cvb_ok "$s"; then decide "V0: cvb_$s.npz present - kept (GPU_V_REBUILD=1 rebuilds)"; continue; fi
  if [ "$s" = train ]; then
    step "v_cvb_build_train" $AR --config $C cvb-build --split train --cv-days "$CV_DAYS" --cv-lag "$CV_LAG" --cv-passes "$PASSES" || { decide "V0 train failed - stop"; exit 1; }
  else
    step "v_cvb_build_$s" $AR --config $C cvb-build --split "$s" || { decide "V0 $s failed - stop"; exit 1; }
  fi
done
for s in val test train; do
  cvb_ok "$s" || { decide "V0: cvb_$s.npz missing after the build - stop"; exit 1; }
  decide "V0 $s: $(.venv/bin/python -I -c "import json, sys; m = json.load(open(sys.argv[1])); print(f\"{m['entries']:,} entries, rows with links {m['share_rows_with_links']:.1%}, {m['entries_per_linked_row']:.2f} per linked row\")" "$OUT/cvb_$s.json")"
done
[ "$STOP" = V0 ] && { decide "stop after V0 (GPU_V_STOP_AFTER)"; exit 0; }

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
ctrl() { echo "NN_Vt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
cvb()  { echo "NN_Vt4_ep4_${BASE_X}_cvb_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
for s in $SEEDS; do
  run "v_ctrl_s$s" "$(ctrl "$s")" "$s" --label NN_Vt4_ep4 --epochs 4
  run "v_cvb_s$s"  "$(cvb "$s")"  "$s" --label NN_Vt4_ep4 --epochs 4 --cv-bias
done
tr=(); ct=(); n_seeds=0
for s in $SEEDS; do
  n_seeds=$((n_seeds + 1))
  [ -f "$OUT/$(cvb "$s")_last_val.parquet" ] && [ -f "$OUT/$(ctrl "$s")_last_val.parquet" ] \
    && { tr+=(--treat "$(cvb "$s")_last"); ct+=(--control "$(ctrl "$s")_last"); }
done
gate_rc=2
if [ ${#tr[@]} -gt 0 ]; then
  $AR --config $C nn-gate --name V1 --halves B "${tr[@]}" "${ct[@]}" --min-gain 0.0004 | tee -a logs/v_decisions.txt
  gate_rc=${PIPESTATUS[0]}
fi
pairs=$(( ${#tr[@]} / 2 ))
if [ "$gate_rc" -eq 0 ] && [ "$pairs" -lt "$n_seeds" ]; then
  decide "gate V1 passed on $pairs of $n_seeds seeds only - counted as FAIL (every seed must be paired)"; gate_rc=1
fi

pack() {
  scripts/pack_results.sh l4_v "${stems[@]}"
  zip -qj results_l4_v.zip "$OUT"/cvb_*.json "$OUT/cvb_val.npz" "$OUT/cvb_test.npz" 2>/dev/null
  decide "stage V done: ${#stems[@]} runs packed in results_l4_v.zip"
}
if [ "$STOP" = V1 ]; then decide "stop after V1 (GPU_V_STOP_AFTER; gate exit $gate_rc)"; pack; exit 0; fi
case $FULL in
  always) go=1; decide "V2: GPU_V_FULL=always (gate exit $gate_rc)" ;;
  never)  go=0; decide "V2: GPU_V_FULL=never (gate exit $gate_rc)" ;;
  *)      if [ "$gate_rc" -eq 0 ]; then go=1; decide "gate V1 PASS -> V2 (the M3 trio at ep6 with --cv-bias)"
          else go=0; decide "gate V1 exit $gate_rc (1 = fail, 2 = files missing) -> no V2; stage V ends with the ep4 pairs"; fi ;;
esac

if [ "$go" -eq 1 ]; then
  run "v2_cvb_ple_s0" "NN_Vt4_ep6_${BASE_X}_cvb_ple_${PT}_kd0.5_k3cv_wa_s0" 0 --label NN_Vt4_ep6 --epochs 6 --cv-bias
  RECIPE=(--num-emb linear "${POS[@]}" --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv)
  for s in 0 1; do
    run "v2_cvb_linear_s$s" "NN_Vt4_ep6_${BASE_X}_cvb_${PT}_kd0.5_k3cv_wa_s$s" "$s" --label NN_Vt4_ep6 --epochs 6 --cv-bias
  done
fi
pack
