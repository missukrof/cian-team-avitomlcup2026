#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; TAU=7
DRY="${RF_DRY:-0}"
FAMS="${RF_FAMILIES:-FX ZKDA VCVB ZMUON}"
mkdir -p logs
decide() { echo "[$(ts)] $*" | tee -a logs/rf_decisions.txt; }

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
done
for b in sp st cv fm; do for s in train val test; do
  npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz (block $b)"; fail=1; }
done; done
for s in val test; do
  { npz_ok "$OUT/cvb_$s.npz" && [ -f "$OUT/cvb_$s.json" ]; } || { echo "missing $OUT/cvb_$s.npz / .json (stage V pairs)"; fail=1; }
done
[ -f "$OUT/cvb_train.json" ] || [ -f logs/rf_cvb_train_expected.json ] || { echo "no cvb_train.json of the original build to check the rebuild against"; fail=1; }
{ [ -f "$OUT/teacher_k3cv_train.npy" ] && [ -f "$OUT/teacher_k3cv_train.json" ]; } || { echo "no $OUT/teacher_k3cv_train.npy / .json"; fail=1; }
HELP=$($AR --config $C nn-train --help 2>&1)
for o in --recency-tau --z-opt --z-kd-off-frac --cv-bias --max-steps --skip-test --extra --teacher --label; do
  grep -q -- "$o" <<< "$HELP" || { echo "nn-train has no $o"; fail=1; }
done
$AR --config $C --help 2>&1 | grep -q "cvb-build" || { echo "no cvb-build command"; fail=1; }
for f in $FAMS; do case $f in FX|ZKDA|VCVB|ZMUON) ;; *) echo "unknown family $f"; fail=1 ;; esac; done
old=$(ls "$OUT"/NN_FXt4_ep4_*rec7*_last_val.parquet "$OUT"/NN_Zt4_ep4_*rec7*_last_val.parquet "$OUT"/NN_Vt4_ep4_*rec7*_last_val.parquet 2>/dev/null | head -3)
[ -z "$old" ] || { echo "outputs of this stage exist already: $old"; fail=1; }
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage RF pre-check failed - nothing started"; exit 1; }
echo "[$(ts)] stage RF pre-check passed (families: $FAMS)"
[ "$DRY" = 1 ] && { echo "[$(ts)] RF_DRY=1: stop after the pre-check"; exit 0; }
need_free_gb 4 || exit 1
decide "stage RF: tau $TAU | families $FAMS | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB | used memory $(mem_used_mb) MB"

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
B=(--epochs 4 --num-emb ple "${POS[@]}" --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv)
args_of() {
  case $1 in
    FX) echo "--label NN_FXt4_ep4 --extra fm" ;;
    ZKDA) echo "--label NN_Zt4_ep4 --z-kd-off-frac 0.25" ;;
    VCVB) echo "--label NN_Vt4_ep4 --cv-bias" ;;
    ZMUON) echo "--label NN_Zt4_ep4 --z-opt muon" ;;
  esac
}
seeds_of() { case $1 in FX) echo "0 1 2" ;; *) echo "0 1" ;; esac; }

VCVB_OK=1
if grep -qw VCVB <<< "$FAMS"; then
  if npz_ok "$OUT/cvb_train.npz"; then
    decide "RF0: cvb_train.npz present - kept"
  else
    [ -f logs/rf_cvb_train_expected.json ] || cp "$OUT/cvb_train.json" logs/rf_cvb_train_expected.json
    step "rf_cvb_build_train" $AR --config $C cvb-build --split train --cv-days 20708,20709,20710,20713,20714,20715 --cv-lag 5 --cv-passes 24 \
      || { VCVB_OK=0; decide "RF0: cvb-build failed - VCVB skipped"; }
    if [ "$VCVB_OK" = 1 ]; then
      chk=$(.venv/bin/python -I -c "
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
keys = ('entries', 'store_rows', 'rows_with_links', 'unmatched_pairs', 'days', 'lag', 'window', 'fingerprint')
bad = [k for k in keys if a.get(k) != b.get(k)]
print(('OK ' if not bad else 'MISMATCH ' + ','.join(bad) + ' ') + f\"entries {b.get('entries'):,} (original {a.get('entries'):,}), rows with links {b.get('rows_with_links'):,}\")
sys.exit(1 if bad else 0)" logs/rf_cvb_train_expected.json "$OUT/cvb_train.json" 2>&1) || VCVB_OK=0
      decide "RF0: rebuilt cvb_train against the original build: $chk"
      [ "$VCVB_OK" = 1 ] || decide "RF0: the rebuild differs from the original - VCVB skipped (the other families go on)"
    fi
  fi
fi

lastlog() {
  .venv/bin/python -I -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1])); v = json.load(open(f[0]))[-1].get(sys.argv[2], float('nan')) if f else float('nan'); print(v)" \
    "$OUT/${1}_*_log.json" "$2"
}
RUN_FAMS=""
rm -f "$OUT"/NN_RFsmoke*
for f in $FAMS; do
  [ "$f" = VCVB ] && [ "$VCVB_OK" = 0 ] && continue
  fa=$(args_of "$f"); fa=${fa/--label NN_[A-Za-z0-9_]*t4_ep4/--label NN_RFsmoke$f}
  if step "rf_smoke_$f" $AR --config $C nn-train --seed 0 "${B[@]}" $fa --epochs 1 --max-steps 30 --skip-test --recency-tau "$TAU"; then
    l=$(lastlog "NN_RFsmoke$f" loss); k=$(lastlog "NN_RFsmoke$f" kd_loss)
    if .venv/bin/python -I -c "import math, sys; sys.exit(0 if all(math.isfinite(float(v)) for v in sys.argv[1:]) else 1)" "$l" "$k"; then
      decide "RF1 smoke $f: loss $l, kd_loss $k - PASS"; RUN_FAMS="$RUN_FAMS $f"
    else
      decide "RF1 smoke $f: loss $l, kd_loss $k - not finite, family skipped"
    fi
  else
    decide "RF1 smoke $f FAILED (see >>> rf_smoke_$f) - family skipped"
  fi
done
rm -f "$OUT"/NN_RFsmoke*
[ -n "$RUN_FAMS" ] || { decide "no family passed its smoke - stage RF stopped"; exit 1; }

stems=()
for f in $RUN_FAMS; do
  for s in $(seeds_of "$f"); do
    need_free_gb 2 || { decide "disk below 2 GB - stopped before $f s$s"; break 2; }
    mark=$(mktemp -p logs rf_mark.XXXX)
    if step "rf_${f}_s$s" $AR --config $C nn-train --seed "$s" "${B[@]}" $(args_of "$f") --recency-tau "$TAU"; then
      lab=$(args_of "$f" | awk '{print $2}')
      found=$(find "$OUT" -maxdepth 1 -newer "$mark" -name "${lab}_*rec${TAU}*_s${s}_last_val.parquet" | head -2)
      if [ "$(echo "$found" | grep -c .)" = 1 ]; then
        st=$(basename "$found" _last_val.parquet); stems+=("$st"); decide "RF2 $f s$s: $st"
      else
        decide "WARNING: RF2 $f s$s finished but its _last_val file was not found uniquely: '$found'"
      fi
    else
      decide "WARNING: RF2 $f s$s failed (see >>> / <<<)"
    fi
    rm -f "$mark"
  done
done

if [ ${#stems[@]} -gt 0 ]; then
  scripts/pack_results.sh l4_rf "${stems[@]}" | tee -a logs/rf_decisions.txt
  sha256sum results_l4_rf.zip > logs/rf_files.sha256
fi
printf '%s\n' "${stems[@]}" > logs/rf_stems.txt
decide "stage RF done: ${#stems[@]} runs packed (logs/rf_stems.txt)"
echo "$(ts) ${#stems[@]}" > logs/rf_done.txt
