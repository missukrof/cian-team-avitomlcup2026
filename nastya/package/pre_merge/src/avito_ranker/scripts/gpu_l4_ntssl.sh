#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
DRY="${DRY:-0}"
SEEDS="${GPU_NTSSL_SEEDS:-1 2}"
for s in $SEEDS; do case $s in [1-9]) ;; *) echo "bad seed $s in GPU_NTSSL_SEEDS (1..9; seed 0 is NT1)"; exit 1 ;; esac; done
WAIT_PID="${GPU_NTSSL_WAIT_PID:-$(pgrep -o -f 'bash scripts/gpu_l4_nt\.s[h]' 2>/dev/null || true)}"
case "$WAIT_PID" in ""|*[!0-9]*) [ -z "$WAIT_PID" ] || { echo "GPU_NTSSL_WAIT_PID must be a number, got '$WAIT_PID'"; exit 1; } ;; esac
if [ "$DRY" != 1 ]; then
  if [ -n "$WAIT_PID" ]; then
    echo "[$(date '+%F %T')] stage NT continuation (ssl seeds $SEEDS): waiting for gpu_l4_nt.sh, pid $WAIT_PID"
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 2; done
    echo "[$(date '+%F %T')] pid $WAIT_PID is gone - taking the GPU lock"
  else
    echo "[$(date '+%F %T')] stage NT continuation: no running gpu_l4_nt.sh found - taking the GPU lock now"
  fi
  source scripts/_common.sh
else
  AR=".venv/bin/avito-ranker"; ts() { date '+%F %T'; }
  step() { local name="$1"; shift; echo "DRY >>> $name: $*"; return 0; }
fi
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
W=0.2; EVERY=4; PT=tower_pd0.3_aux0.5; BASE_X="b_hist_xsp-st-cv-fm"; SPLIT_TAG=vt
POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
RECIPE=(--num-emb ple "${POS[@]}" --extra sp --extra st --extra cv --extra fm)
SSL=(--rc-weight "$W" --rc-extra-every "$EVERY" --rc-extra-split val --rc-extra-split test)
stem_of() { case $1 in ctrl) echo "NN_NTt4_ep4_${BASE_X}_ple_${PT}_wa_s$2" ;; ssl) echo "NN_NTt4_ep4_${BASE_X}_ple_${PT}_rc${W}${SPLIT_TAG}_wa_s$2" ;; esac; }
decide() { echo "[$(ts)] $*" | tee -a logs/nt_decisions.txt; }

if [ "$DRY" != 1 ]; then
  fail=0
  for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
    npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
  done
  for b in sp st cv fm; do for sp in train val test; do
    npz_ok "$OUT/xext_${sp}_${b}.npz" || { echo "missing or broken $OUT/xext_${sp}_${b}.npz"; fail=1; }
  done; done
  $AR --config $C nn-train --help | grep -q -- "--rc-extra-split" || { echo "nn-train has no --rc-extra-split"; fail=1; }
  [ -f "$OUT/$(stem_of ssl 0)_last_val.parquet" ] || { echo "the seed-0 ssl student $(stem_of ssl 0) is not here: the stem pattern changed?"; fail=1; }
  [ "$fail" -eq 0 ] || { echo "[$(ts)] stage NT continuation: pre-check failed - nothing started"; exit 1; }
  need_free_gb "${GPU_NTSSL_MIN_FREE_GB:-2}" || exit 1
  decide "stage NT continuation: arm ssl on seeds '$SEEDS' (screen rule: drop an arm only if it is worse than its control by >= 0.0005)"
fi

stems=()
for s in $SEEDS; do
  stem=$(stem_of ssl "$s")
  if [ "$DRY" != 1 ] && [ -f "$OUT/${stem}_last_val.parquet" ] && [ -f "$OUT/${stem}_last_test.parquet" ]; then
    decide "nt_ssl_s$s: last-weights scores already exist - not retrained"; stems+=("$stem"); continue
  fi
  if step "nt_ssl_s$s" $AR --config $C nn-train --seed "$s" "${RECIPE[@]}" --label NN_NTt4_ep4 --epochs 4 "${SSL[@]}"; then
    if [ "$DRY" = 1 ]; then echo "DRY     expected stem: $stem"
    elif [ -f "$OUT/${stem}_last_val.parquet" ]; then stems+=("$stem")
    else decide "WARNING: nt_ssl_s$s finished without ${stem}_last_val.parquet"; fi
  else
    decide "WARNING: nt_ssl_s$s failed (see >>> / <<< above)"
  fi
done
[ "$DRY" = 1 ] && { echo "DRY: pack would be scripts/pack_results.sh l4_nt_ssl12 <stems>; nothing was run"; exit 0; }

tr=(); ct=()
for s in 0 $SEEDS; do
  a="$OUT/$(stem_of ssl "$s")_last_val.parquet"; b="$OUT/$(stem_of ctrl "$s")_last_val.parquet"
  if [ -f "$a" ] && [ -f "$b" ]; then
    tr+=(--treat "$(stem_of ssl "$s")_last"); ct+=(--control "$(stem_of ctrl "$s")_last")
    [ "$s" = 0 ] || $AR --config $C nn-gate --name "NTssl-s$s" --treat "$(stem_of ssl "$s")_last" --control "$(stem_of ctrl "$s")_last" --min-gain 0.0005 2>&1 | tee -a logs/nt_decisions.txt
  else
    decide "seed $s: no ssl / ctrl pair for the gate ($(basename "$a") or $(basename "$b") missing)"
  fi
done
if [ ${#tr[@]} -ge 4 ]; then
  $AR --config $C nn-gate --name NTssl-all --min-gain 0.0005 "${tr[@]}" "${ct[@]}" 2>&1 | tee -a logs/nt_decisions.txt
fi
if [ ${#stems[@]} -gt 0 ]; then scripts/pack_results.sh l4_nt_ssl12 "${stems[@]}"; fi
decide "stage NT continuation done: ${#stems[@]} ssl runs packed in results_l4_nt_ssl12.zip ($(ls -la results_l4_nt_ssl12.zip 2>/dev/null | awk '{print $5}') bytes); free disk $(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}') GB"
