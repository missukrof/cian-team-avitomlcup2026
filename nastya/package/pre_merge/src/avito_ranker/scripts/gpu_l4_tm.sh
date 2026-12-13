#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
DRY="${TM_DRY:-0}"
FAMS="${TM_FAMILIES:-FX ZKDA}"
SEEDS="${TM_SEEDS:-0 1}"
LM=(--lm 4 --lm-dim 128)
mkdir -p logs
decide() { echo "[$(ts)] $*" | tee -a logs/tm_decisions.txt; }

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
done
for b in sp st cv fm; do for s in train val test; do
  npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz (block $b)"; fail=1; }
done; done
{ [ -f "$OUT/teacher_k3cv_train.npy" ] && [ -f "$OUT/teacher_k3cv_train.json" ]; } || { echo "no $OUT/teacher_k3cv_train.npy / .json"; fail=1; }
HELP=$($AR --config $C nn-train --help 2>&1)
for o in --lm --lm-dim --z-kd-off-frac --extra --teacher --label --skip-test --max-steps; do
  grep -q -- "$o" <<< "$HELP" || { echo "nn-train has no $o (stage TM code missing?)"; fail=1; }
done
for f in $FAMS; do case $f in FX|ZKDA) ;; *) echo "unknown family $f"; fail=1 ;; esac; done
old=$(ls "$OUT"/NN_*t4_ep4_*_lm4x128_*_last_val.parquet 2>/dev/null | head -3)
[ -z "$old" ] || { echo "outputs of this stage exist already: $old"; fail=1; }
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_learned_metrics.py 2>&1 | tail -1 | tee logs/tm_tests.txt
grep -q " passed" logs/tm_tests.txt && ! grep -q "failed\|error" logs/tm_tests.txt || { echo "stage TM tests failed on this machine"; fail=1; }
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage TM pre-check failed - nothing started"; exit 1; }
echo "[$(ts)] stage TM pre-check passed (families: $FAMS, seeds: $SEEDS)"
[ "$DRY" = 1 ] && { echo "[$(ts)] TM_DRY=1: stop after the pre-check"; exit 0; }
need_free_gb 2 || exit 1
decide "stage TM: ${LM[*]} | families $FAMS | seeds $SEEDS | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
B=(--epochs 4 --num-emb ple "${POS[@]}" --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv)
args_of() {
  case $1 in
    FX) echo "--label NN_FXt4_ep4 --extra fm" ;;
    ZKDA) echo "--label NN_Zt4_ep4 --z-kd-off-frac 0.25" ;;
  esac
}
lastlog() {
  .venv/bin/python -I -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1])); v = json.load(open(f[0]))[-1].get(sys.argv[2], float('nan')) if f else float('nan'); print(v)" \
    "$OUT/${1}_*_log.json" "$2"
}

RUN_FAMS=""
rm -f "$OUT"/NN_TMsmoke*
for f in $FAMS; do
  fa=$(args_of "$f"); fa=${fa/--label NN_[A-Za-z0-9_]*t4_ep4/--label NN_TMsmoke$f}
  if step "tm_smoke_$f" $AR --config $C nn-train --seed 0 "${B[@]}" $fa "${LM[@]}" --epochs 1 --max-steps 30 --skip-test; then
    l=$(lastlog "NN_TMsmoke$f" loss); k=$(lastlog "NN_TMsmoke$f" kd_loss)
    if .venv/bin/python -I -c "import math, sys; sys.exit(0 if all(math.isfinite(float(v)) for v in sys.argv[1:]) else 1)" "$l" "$k"; then
      decide "TM1 smoke $f: loss $l, kd_loss $k - PASS"; RUN_FAMS="$RUN_FAMS $f"
    else
      decide "TM1 smoke $f: loss $l, kd_loss $k - not finite, family skipped"
    fi
  else
    decide "TM1 smoke $f FAILED (see >>> tm_smoke_$f) - family skipped"
  fi
done
rm -f "$OUT"/NN_TMsmoke*
[ -n "$RUN_FAMS" ] || { decide "no family passed its smoke - stage TM stopped"; exit 1; }

stems=()
for f in $RUN_FAMS; do
  for s in $SEEDS; do
    need_free_gb 2 || { decide "disk below 2 GB - stopped before $f s$s"; break 2; }
    mark=$(mktemp -p logs tm_mark.XXXX)
    if step "tm_${f}_s$s" $AR --config $C nn-train --seed "$s" "${B[@]}" $(args_of "$f") "${LM[@]}"; then
      lab=$(args_of "$f" | awk '{print $2}')
      found=$(find "$OUT" -maxdepth 1 -newer "$mark" -name "${lab}_*_lm4x128_*_s${s}_last_val.parquet" | head -2)
      if [ "$(echo "$found" | grep -c .)" = 1 ]; then
        st=$(basename "$found" _last_val.parquet); stems+=("$st"); decide "TM2 $f s$s: $st"
      else
        decide "WARNING: TM2 $f s$s finished but its _last_val file was not found uniquely: '$found'"
      fi
    else
      decide "WARNING: TM2 $f s$s failed (see >>> / <<<)"
    fi
    rm -f "$mark"
  done
done

if [ ${#stems[@]} -gt 0 ]; then
  scripts/pack_results.sh l4_tm "${stems[@]}" | tee -a logs/tm_decisions.txt
  sha256sum results_l4_tm.zip > logs/tm_files.sha256
fi
printf '%s\n' "${stems[@]}" > logs/tm_stems.txt
decide "stage TM done: ${#stems[@]} runs packed (logs/tm_stems.txt)"
echo "$(ts) ${#stems[@]}" > logs/tm_done.txt
