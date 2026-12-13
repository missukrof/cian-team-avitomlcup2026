#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${PW_SEEDS:-0 1 2}"; ARMS="${PW_ARMS:-pw}"; STEPS="${PW_STEPS:-12000}"; EVERY="${PW_EVERY:-2}"; PAR="${PAR:-2}"
W="${PW_RC_WEIGHT:-0.2}"; RC_EVERY="${PW_RC_EVERY:-4}"; LABEL="${PW_LABEL:-NN_PW_ep4}"
PT=tower_pd0.3_aux0.5
fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }; done
for b in sp st cv; do for s in train val test; do npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing $OUT/xext_${s}_${b}.npz"; fail=1; }; done; done
[ -f "$OUT/teacher_k3cv_train.npy" ] || { echo "no $OUT/teacher_k3cv_train.npy"; fail=1; }
ls ../files/competition/val/impressions/*.parquet >/dev/null 2>&1 || { echo "no raw val impressions (--pw-no-anon reads the user ids)"; fail=1; }
$AR --config $C nn-train --help | grep -q -- "--pw-steps" || { echo "nn-train has no --pw-steps: this is not the stage-PW code"; fail=1; }
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage PW pre-check failed - nothing started"; exit 1; }
mkdir -p logs; : > logs/pw_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/pw_decisions.txt; }
ktag() { awk -v s="$1" 'BEGIN { printf "%g", s / 1000 }'; }
PWTAG="_pw$(ktag "$STEPS")kv$([ "$EVERY" = 2 ] || echo "e$EVERY")"
ctrl() { echo "NN_V4c_ep4_b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
stem() {
  case "$1" in
    pw)  echo "${LABEL}_b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv${PWTAG}_wa_s$2" ;;
    pwc) echo "${LABEL}_b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv_rc${W}vn${PWTAG}_wa_s$2" ;;
  esac
}
decide "stage PW: arms $ARMS | seeds $SEEDS | warm-up $STEPS steps, val batch every $EVERY | pwc: rc $W every $RC_EVERY | runs at once: $PAR | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB | code $(python3 -c "import hashlib,glob;print(hashlib.sha256(b''.join(open(f,'rb').read() for f in sorted(glob.glob('avito_ranker/**/*.py', recursive=True)))).hexdigest()[:12])")"
for s in $SEEDS; do [ -f "$OUT/$(ctrl "$s")_last_val.parquet" ] || decide "WARNING: no control $(ctrl "$s") of this session yet"; done

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
BASE=(--num-emb ple "${POS[@]}" --teacher k3cv --kd-weight 0.5 --extra sp --extra st --extra cv)
PWA=(--pw-steps "$STEPS" --pw-extra-every "$EVERY")
MAXS=(); [ -n "${PW_MAX_STEPS:-}" ] && MAXS=(--max-steps "$PW_MAX_STEPS")
one() {
  local arm=$1 s=$2 t0=$SECONDS extra=()
  [ "$arm" = pwc ] && extra=(--rc-weight "$W" --rc-extra-every "$RC_EVERY" --rc-no-anon)
  local name; name=$(stem "$arm" "$s")
  if [ -f "$OUT/${name}_last_val.parquet" ] && [ -f "$OUT/${name}_last_test.parquet" ] && [ -z "${PW_MAX_STEPS:-}" ]; then
    echo "[$(ts)] === ${arm}_s$s: scores present - kept"; return 0
  fi
  echo "[$(ts)] >>> ${arm}_s$s ($name)"
  $AR --config $C nn-train --label "$LABEL" --seed "$s" --epochs 4 "${BASE[@]}" "${PWA[@]}" "${extra[@]}" "${MAXS[@]}" > "logs/pw_${arm}_s$s.log" 2>&1
  local rc=$?
  echo "[$(ts)] <<< ${arm}_s$s: exit $rc, $(( (SECONDS - t0) / 60 )) min; warm-up $(grep -h 'warm-up step' "logs/pw_${arm}_s$s.log" | tail -1 | sed -E 's/^ *warm-up step //'); $(grep -h 'weights last:' "logs/pw_${arm}_s$s.log" | tail -1 | sed -E 's/.*weights last: //; s/ \(diff.*//')"
  return $rc
}
jobs_list=()
for s in $SEEDS; do for a in $ARMS; do jobs_list+=("$a $s"); done; done
i=0
while [ $i -lt ${#jobs_list[@]} ]; do
  pids=(); names=()
  for j in $(seq 0 $((PAR - 1))); do
    [ $((i + j)) -lt ${#jobs_list[@]} ] || break
    one ${jobs_list[$((i + j))]} & pids+=($!); names+=("${jobs_list[$((i + j))]}")
  done
  for k in "${!pids[@]}"; do wait "${pids[$k]}" || decide "WARNING: run '${names[$k]}' failed"; done
  i=$((i + PAR))
done
stems=()
for a in $ARMS; do
  tr=(); ct=()
  for s in $SEEDS; do
    st_=$(stem "$a" "$s")
    if [ -f "$OUT/${st_}_last_val.parquet" ] && [ -f "$OUT/${st_}_last_test.parquet" ]; then stems+=("$st_"); else decide "WARNING: no ${st_}_last_{val,test}.parquet"; continue; fi
    [ -f "$OUT/$(ctrl "$s")_last_val.parquet" ] && { tr+=(--treat "${st_}_last"); ct+=(--control "$(ctrl "$s")_last"); }
  done
  if [ ${#tr[@]} -gt 0 ]; then
    $AR --config $C nn-gate --name "PW_$a" --halves both "${tr[@]}" "${ct[@]}" --min-gain 0.0004 | tee -a logs/pw_decisions.txt
    decide "gate PW_$a exit ${PIPESTATUS[0]} - information only; stage_pw_probe.py decides inside the finals on key N"
  fi
done
rm -f results_pw.zip
for st_ in "${stems[@]}"; do zip -qj results_pw.zip "$OUT/${st_}_last_val.parquet" "$OUT/${st_}_last_test.parquet"; done
zip -qj results_pw.zip logs/pw_decisions.txt logs/pw_*.log 2>/dev/null
decide "stage PW done: ${#stems[@]} students packed in results_pw.zip ($(du -h results_pw.zip 2>/dev/null | cut -f1)); sha256 $(sha256sum results_pw.zip 2>/dev/null | cut -c1-16)"
