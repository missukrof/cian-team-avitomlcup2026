#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
ARMS="${GPU_Z_ARMS:-muon fc hd2 kdh div cl sam rn kda}"
SEEDS="${GPU_Z_SEEDS:-0 1}"
SMOKE="${GPU_Z_SMOKE:-1}"
SCREEN="${GPU_Z_SCREEN:-1}"
OWNC="${GPU_Z_OWN_CTRL:-1}"
PT=tower_pd0.3_aux0.5
BASE_X="b_hist_xsp-st-cv"
PY=.venv/bin/python

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }; done
for b in sp st cv; do for s in train val test; do npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz (stages K / M)"; fail=1; }; done; done
[ -f "$OUT/teacher_k3cv_train.npy" ] || { echo "no $OUT/teacher_k3cv_train.npy (stage M teacher; rebuild: gpu_l4_m.sh M0)"; fail=1; }
$AR --config $C nn-train --help | grep -q -- "--z-opt" || { echo "nn-train has no --z-* options: unpack the stage-Z code"; fail=1; }
for a in $ARMS; do case $a in muon|fc|hd2|kdh|div|cl|sam|rn|kda) ;; *) echo "unknown arm $a"; fail=1 ;; esac; done
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
$PY -m pytest -q tests/test_package_z.py -p no:cacheprovider >/dev/null 2>&1 || { echo "tests/test_package_z.py fails on this machine"; fail=1; }
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage Z pre-check failed - nothing started"; exit 1; }
need_free_gb "${GPU_Z_MIN_FREE_GB:-3}" || exit 1
mkdir -p logs; : > logs/z_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/z_decisions.txt; }
decide "stage Z: arms $ARMS | seeds $SEEDS | smoke $SMOKE screen $SCREEN own-control $OWNC | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
RECIPE=(--num-emb ple "${POS[@]}" --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv)
flags() {
  case $1 in
    muon) echo "--z-opt muon" ;;
    fc)   echo "--z-fc-rate 0.15 --z-fc-emb 0.1 --z-off-frac 0.25" ;;
    hd2)  echo "--z-hd-sample 0.3 --z-hd-item 0.3" ;;
    kdh)  echo "--z-kd-head" ;;
    div)  echo "--z-div-weight 0.3 --kd-weight 0.25" ;;
    cl)   echo "--z-fc-rate 0.15 --z-fc-emb 0.1 --z-cl-weight 0.3 --z-off-frac 0.25" ;;
    sam)  echo "--z-sam-rho 0.05" ;;
    rn)   echo "--z-rn" ;;
    kda)  echo "--z-kd-off-frac 0.25" ;;
  esac
}
stem() { $PY -I -c "from avito_ranker.nn.package import arm_stem; print(arm_stem('$1', $2))"; }
yctrl() { echo "NN_Yt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
zctrl() { echo "NN_Zt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
num() { $PY -I -c "import sys; print(f'{float(sys.argv[1]):g}')" "$1"; }
gate_mean() {
  local name=$1 mg=$2; shift 2
  local tr=() ct=()
  while [ $# -ge 2 ]; do tr+=(--treat "$1"); ct+=(--control "$2"); shift 2; done
  local out rc
  out=$($AR --config $C nn-gate --name "$name" --halves both --min-gain "$mg" "${tr[@]}" "${ct[@]}" 2>&1); rc=$?
  echo "$out" >> logs/z_decisions.txt
  echo "$out" | grep "mean of" | sed -E 's/.* mean ([+-]?[0-9.]+) .*/\1/'
  return $rc
}

lastlog() {
  $PY -I -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1])); v = json.load(open(f[0]))[-1].get(sys.argv[2], float('nan')) if f else float('nan'); print(v)" \
    "$OUT/${1}_*_log.json" "$2"
}
if [ "$SMOKE" = 1 ]; then
  rm -f "$OUT"/NN_Zsmoke*
  ok=1
  step "z_smoke_A" $AR --config $C nn-train --seed 0 "${RECIPE[@]}" --label NN_ZsmokeA --epochs 1 --max-steps 30 --skip-test || ok=0
  step "z_smoke_B" $AR --config $C nn-train --seed 0 "${RECIPE[@]}" --label NN_ZsmokeB --epochs 1 --max-steps 30 --skip-test \
       --z-opt muon --z-sam-rho 0.05 --z-sam-every 2 --z-hd-sample 0.3 --z-hd-item 0.3 --z-fc-rate 0.15 --z-fc-emb 0.1 --z-off-frac 0.25 || ok=0
  step "z_smoke_C" $AR --config $C nn-train --seed 0 "${RECIPE[@]}" --label NN_ZsmokeC --epochs 1 --max-steps 30 --skip-test \
       --z-kd-head --z-div-weight 0.3 --z-fc-rate 0.15 --z-fc-emb 0.1 --z-cl-weight 0.3 --z-off-frac 0.25 --z-kd-off-frac 0.25 --z-rn || ok=0
  if [ "$ok" = 1 ]; then
    la=$(lastlog NN_ZsmokeA loss); lb=$(lastlog NN_ZsmokeB loss); lc=$(lastlog NN_ZsmokeC loss)
    ka=$(lastlog NN_ZsmokeA kd_loss); kc=$(lastlog NN_ZsmokeC kd_loss); cc=$(lastlog NN_ZsmokeC cl_loss)
    verdict=$($PY -I -c "
import math, sys
la, lb, lc, ka, kc, cc = map(float, sys.argv[1:7])
fin = all(math.isfinite(v) for v in (la, lb, lc, ka, kc, cc))
rb = lb / la if la > 0 else float('nan'); rk = kc / ka if ka > 0 else float('nan')
ok = fin and 0.5 <= rb <= 2.0 and rk <= 2.0
print(f\"loss A {la:.4f} B {lb:.4f} (ratio {rb:.2f}, need 0.5..2) C {lc:.4f}; kd_loss A {ka:.4f} C {kc:.4f} (ratio {rk:.2f}, need <= 2); cl_loss C {cc:.4f}; finite {fin} -> {'PASS' if ok else 'STOP'}\")
sys.exit(0 if ok else 1)" "$la" "$lb" "$lc" "$ka" "$kc" "$cc") || ok=0
    decide "Z0 smoke: $verdict"
  else
    decide "Z0 smoke: a smoke run FAILED (see >>> z_smoke_* above)"
  fi
  rm -f "$OUT"/NN_Zsmoke*
  [ "$ok" = 1 ] || { decide "Z0 smoke did not pass - stage Z stopped before any full run"; exit 1; }
fi

stems=()
run() {
  local name=$1 stem=$2 s=$3; shift 3
  if [ -f "$OUT/${stem}_last_val.parquet" ]; then decide "$name: ${stem}_last_val.parquet exists - kept"; stems+=("$stem"); return 0; fi
  if step "$name" $AR --config $C nn-train --seed "$s" "${RECIPE[@]}" "$@"; then
    if [ -f "$OUT/${stem}_last_val.parquet" ]; then stems+=("$stem"); else decide "WARNING: $name finished without ${stem}_last_val.parquet"; fi
  else
    decide "WARNING: $name failed (see >>> / <<< above)"
  fi
}
set -- $SEEDS; S0=$1; shift; REST="$*"
[ -f "$OUT/$(yctrl "$S0")_last_val.parquet" ] || decide "WARNING: seed $S0 has no stage-Y control in $OUT - the screen cannot run (every arm goes on)"
for a in $ARMS; do
  run "z_${a}_s$S0" "$(stem "$a" "$S0")" "$S0" --label NN_Zt4_ep4 --epochs 4 $(flags "$a")
done
ARMS2=""
for a in $ARMS; do
  t="$(stem "$a" "$S0")_last"; c="$(yctrl "$S0")_last"
  if [ "$SCREEN" = 1 ] && [ -f "$OUT/${t}_val.parquet" ] && [ -f "$OUT/${c}_val.parquet" ]; then
    m=$(gate_mean "Z_${a}_seed${S0}" 0 "$t" "$c")
    if $PY -I -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 0 else 1)" "${m:-nan}" 2>/dev/null; then
      decide "screen $a: seed $S0 mean of halves ${m} >= 0 - goes on to seeds ${REST:-none}"; ARMS2="$ARMS2 $a"
    else
      decide "screen $a: seed $S0 mean of halves ${m:-?} < 0 - NOT repeated on the other seeds"
    fi
  else
    ARMS2="$ARMS2 $a"
  fi
done
for s in $REST; do
  [ -f "$OUT/$(yctrl "$s")_last_val.parquet" ] || decide "WARNING: seed $s has no stage-Y control in $OUT (the probe reads the laptop copy)"
  for a in $ARMS2; do
    run "z_${a}_s$s" "$(stem "$a" "$s")" "$s" --label NN_Zt4_ep4 --epochs 4 $(flags "$a")
  done
done

PASSED=""
for a in $ARMS; do
  pairs=()
  for s in $SEEDS; do
    [ -f "$OUT/$(stem "$a" "$s")_last_val.parquet" ] && [ -f "$OUT/$(yctrl "$s")_last_val.parquet" ] && pairs+=("$(stem "$a" "$s")_last" "$(yctrl "$s")_last")
  done
  n=$(( ${#pairs[@]} / 2 ))
  if [ "$n" -eq 0 ]; then decide "gate Z_$a: no complete pair"; continue; fi
  mg=0.0010; [ "$n" -ge 2 ] && mg=0.0007; [ "$n" -ge 3 ] && mg=0.0006          # I258 C2 thresholds T(n)
  if m=$(gate_mean "Z_$a" "$mg" "${pairs[@]}"); then
    decide "gate Z_$a: $n seed(s), mean of halves $m >= T($n) $mg -> PASS (information; stage_z_probe.py decides on last feeds)"; PASSED="$PASSED $a"
  else
    decide "gate Z_$a: $n seed(s), mean of halves ${m:-?} -> no (T($n) $mg)"
  fi
done
if [ -n "$PASSED" ] && [ "$OWNC" = 1 ]; then
  decide "Z2: arms passing the gate:$PASSED - training the plain recipe of seed $S0 in this session as the own control"
  run "z_ctrl_s$S0" "$(zctrl "$S0")" "$S0" --label NN_Zt4_ep4 --epochs 4
  if [ -f "$OUT/$(zctrl "$S0")_last_val.parquet" ]; then
    m=$(gate_mean "Z_ownctrl_vs_Y" 0 "$(zctrl "$S0")_last" "$(yctrl "$S0")_last") || true
    decide "Z2: own control - stage-Y control (seed $S0, mean of halves) = ${m:-?} (the session effect, E54)"
    for a in $PASSED; do
      m=$(gate_mean "Z_${a}_vs_own" 0 "$(stem "$a" "$S0")_last" "$(zctrl "$S0")_last") || true
      decide "Z2: $a seed $S0 vs the own control: mean of halves ${m:-?} (information; the probe decides)"
    done
  fi
fi
scripts/pack_results.sh l4_z "${stems[@]}"
zip -qj results_l4_z.zip logs/z_decisions.txt 2>/dev/null
decide "stage Z done: ${#stems[@]} runs packed in results_l4_z.zip (the stage-Y controls stay in results_l4_y.zip)"
