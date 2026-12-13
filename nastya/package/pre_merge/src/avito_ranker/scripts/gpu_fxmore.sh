#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
PAR="${FXMORE_PAR:-2}"; LABEL="${FXMORE_LABEL:-NN_FXa}"; MORE="${FXMORE_MORE_SEEDS:-3 4 5}"
PT=tower_pd0.3_aux0.5; TEACHER=k3cv
fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }; done
for b in sp st cv fm; do for s in train val test; do npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz"; fail=1; }; done; done
[ -f "$OUT/teacher_${TEACHER}_train.npy" ] || { echo "no $OUT/teacher_${TEACHER}_train.npy"; fail=1; }
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage FXMORE pre-check failed - nothing started"; exit 1; }
mkdir -p logs; : > logs/fxmore_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/fxmore_decisions.txt; }
POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
COMMON=("${POS[@]}" --teacher "$TEACHER" --kd-weight 0.5 --extra sp --extra st --extra cv --extra fm)
MAXS=(); [ -n "${FXMORE_MAX_STEPS:-}" ] && MAXS=(--max-steps "$FXMORE_MAX_STEPS")
JOBS=("trio_ple_s0 6 0 ple" "trio_lin_s0 6 0 linear" "trio_lin_s1 6 1 linear")
for s in $MORE; do JOBS+=("more_s$s 4 $s ple"); done
if [ -n "${FXMORE_JOBS:-}" ]; then
  sel=(); for j in "${JOBS[@]}"; do case " $FXMORE_JOBS " in *" ${j%% *} "*) sel+=("$j") ;; esac; done; JOBS=("${sel[@]}")
fi
stem_of() {
  local numtag=""; [ "$3" = ple ] && numtag=_ple
  echo "${LABEL}_ep$1_b_hist_xsp-st-cv-fm${numtag}_${PT}_kd0.5_${TEACHER}_wa_s$2"
}
running() { pgrep -f "avito-ranker --config .* nn-trai[n]" | wc -l; }
decide "stage FXMORE: ${#JOBS[@]} runs (${JOBS[*]%% *}) | at most $PAR training processes on the machine | block fm $(sha256sum "$OUT/xext_train_fm.npz" | cut -c1-12) | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB | training now: $(running)"
one() {
  local name=$1 ep=$2 s=$3 num=$4 t0=$SECONDS numarg=()
  [ "$num" = ple ] && numarg=(--num-emb ple)
  local stem; stem=$(stem_of "$ep" "$s" "$num")
  if [ -f "$OUT/${stem}_last_val.parquet" ] && [ -f "$OUT/${stem}_last_test.parquet" ] && [ -z "${FXMORE_MAX_STEPS:-}" ]; then
    echo "[$(ts)] === $name: scores present - kept"; return 0
  fi
  echo "[$(ts)] >>> $name ($stem)"
  $AR --config $C nn-train --label "${LABEL}_ep$ep" --seed "$s" --epochs "$ep" "${numarg[@]}" "${COMMON[@]}" "${MAXS[@]}" > "logs/fxmore_$name.log" 2>&1
  local rc=$?
  echo "[$(ts)] <<< $name: exit $rc, $(( (SECONDS - t0) / 60 )) min; $(grep -h 'weights last:' "logs/fxmore_$name.log" | tail -1 | sed -E 's/.*weights last: //; s/ \(diff.*//')"
  [ $rc -eq 0 ] || echo "[$(ts)] WARNING: run '$name' failed" >> logs/fxmore_decisions.txt
  return $rc
}
pids=()
for j in "${JOBS[@]}"; do
  while :; do
    if [ "$(running)" -lt "$PAR" ]; then sleep 20; [ "$(running)" -lt "$PAR" ] && break; else sleep 20; fi
  done
  one $j & pids+=($!)
  sleep 45
done
for p in "${pids[@]}"; do wait "$p"; done
stems=()
for j in "${JOBS[@]}"; do
  set -- $j; st_=$(stem_of "$2" "$3" "$4")
  if [ -f "$OUT/${st_}_last_val.parquet" ] && [ -f "$OUT/${st_}_last_test.parquet" ]; then stems+=("$st_"); else decide "WARNING: no ${st_}_last_{val,test}.parquet"; fi
done
rm -f results_fxmore.zip
for st_ in "${stems[@]}"; do zip -qj results_fxmore.zip "$OUT/${st_}_last_val.parquet" "$OUT/${st_}_last_test.parquet"; done
zip -qj results_fxmore.zip logs/fxmore_decisions.txt "$OUT/xext_fm.json" logs/fxmore_*.log 2>/dev/null
decide "stage FXMORE done: ${#stems[@]} students packed in results_fxmore.zip ($(du -h results_fxmore.zip 2>/dev/null | cut -f1)); sha256 $(sha256sum results_fxmore.zip 2>/dev/null | cut -c1-16)"
