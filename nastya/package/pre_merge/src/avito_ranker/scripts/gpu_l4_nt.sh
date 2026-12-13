#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
W="${GPU_NT_WEIGHT:-0.2}"
EVERY="${GPU_NT_EXTRA_EVERY:-4}"
SPLITS="${GPU_NT_SPLITS:-val test}"
MORE="${GPU_NT_MORE_SEEDS-1 2}"
ARMS="${GPU_NT_ARMS:-ctrl ssl}"
PT=tower_pd0.3_aux0.5
BASE_X="b_hist_xsp-st-cv-fm"

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }
done
for b in sp st cv fm; do for s in train val test; do
  npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing or broken $OUT/xext_${s}_${b}.npz (block $b; stages K / M / FX)"; fail=1; }
done; done
$AR --config $C nn-train --help | grep -q -- "--rc-extra-split" || { echo "nn-train has no --rc-extra-split: unpack the stage-NT code"; fail=1; }
for a in $ARMS; do case $a in ctrl|ssl) ;; *) echo "bad arm $a (ctrl | ssl)"; fail=1 ;; esac; done
for s in $MORE; do case $s in [1-9]) ;; *) echo "bad seed $s in GPU_NT_MORE_SEEDS (1..9; seed 0 is NT1)"; fail=1 ;; esac; done
SPLIT_ARGS=(); SPLIT_TAG=""
for sp in val test; do case " $SPLITS " in *" $sp "*) SPLIT_ARGS+=(--rc-extra-split "$sp"); SPLIT_TAG+="${sp:0:1}" ;; esac; done
for sp in $SPLITS; do case $sp in val|test) ;; *) echo "bad split $sp in GPU_NT_SPLITS (val | test)"; fail=1 ;; esac; done
[ -n "$SPLIT_TAG" ] || { echo "GPU_NT_SPLITS is empty"; fail=1; }
.venv/bin/python -I -c "import sys; w = float(sys.argv[1]); sys.exit(0 if w > 0 else 1)" "$W" 2>/dev/null || { echo "GPU_NT_WEIGHT must be > 0, got '$W'"; fail=1; }
case $EVERY in [1-9]|[1-9][0-9]) ;; *) echo "GPU_NT_EXTRA_EVERY must be 1..99, got '$EVERY'"; fail=1 ;; esac
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage NT pre-check failed - nothing started"; exit 1; }
need_free_gb "${GPU_NT_MIN_FREE_GB:-2}" || exit 1
mkdir -p logs; : > logs/nt_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/nt_decisions.txt; }
decide "stage NT: no teacher, blocks sp st cv fm | arms $ARMS on seed 0, then seeds '$MORE' of the chosen arm | objective weight $W, extra batches every $EVERY steps from '$SPLITS' | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
RECIPE=(--num-emb ple "${POS[@]}" --extra sp --extra st --extra cv --extra fm)
SSL=(--rc-weight "$W" --rc-extra-every "$EVERY" "${SPLIT_ARGS[@]}")
WT=$(.venv/bin/python -I -c "import sys; print(f'{float(sys.argv[1]):g}')" "$W")
stem_of() { case $1 in ctrl) echo "NN_NTt4_ep4_${BASE_X}_ple_${PT}_wa_s$2" ;; ssl) echo "NN_NTt4_ep4_${BASE_X}_ple_${PT}_rc${WT}${SPLIT_TAG}_wa_s$2" ;; esac; }
yctrl() { echo "NN_Yt4_ep4_b_hist_xsp-st-cv_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
stems=()
run() {
  local a=$1 s=$2 stem; stem=$(stem_of "$a" "$s")
  local extra=(); [ "$a" = ssl ] && extra=("${SSL[@]}")
  if step "nt_${a}_s$s" $AR --config $C nn-train --seed "$s" "${RECIPE[@]}" --label NN_NTt4_ep4 --epochs 4 "${extra[@]}"; then
    if [ -f "$OUT/${stem}_last_val.parquet" ]; then stems+=("$stem"); else decide "WARNING: nt_${a}_s$s finished without ${stem}_last_val.parquet"; fi
  else
    decide "WARNING: nt_${a}_s$s failed (see >>> / <<< above)"
  fi
}
have() { [ -f "$OUT/$(stem_of "$1" "$2")_last_val.parquet" ]; }
pack() {
  if [ ${#stems[@]} -gt 0 ]; then scripts/pack_results.sh l4_nt "${stems[@]}"; fi
  zip -qj results_l4_nt.zip logs/nt_decisions.txt 2>/dev/null
}

for a in $ARMS; do run "$a" 0; done
CHOSEN=""
if have ctrl 0 && have ssl 0; then
  $AR --config $C nn-gate --name NT-G1 --treat "$(stem_of ssl 0)_last" --control "$(stem_of ctrl 0)_last" --min-gain 0.0005 | tee -a logs/nt_decisions.txt
  g1=${PIPESTATUS[0]}
  if [ "$g1" -eq 0 ]; then CHOSEN=ssl; else CHOSEN=ctrl; fi
  decide "NT1 arm choice: nn-gate ssl vs ctrl exit $g1 (0 pass) -> the other seeds train '$CHOSEN' (information: the probe's G1 needs >= +0.0010)"
elif have ssl 0; then CHOSEN=ssl; decide "NT1: only the arm ssl finished -> it goes on"
elif have ctrl 0; then CHOSEN=ctrl; decide "NT1: only the arm ctrl finished -> it goes on"
else decide "NT1: no arm finished - stop"; pack; exit 1
fi
if [ -f "$OUT/$(yctrl 0)_last_val.parquet" ]; then
  $AR --config $C nn-gate --name NT-weak --treat "$(yctrl 0)_last" --control "$(stem_of "$CHOSEN" 0)_last" --min-gain 0.0030 | tee -a logs/nt_decisions.txt
  weak=${PIPESTATUS[0]}
  if [ "$weak" -eq 0 ]; then
    decide "stop rule: the stage-Y control of seed 0 beats '$CHOSEN' by >= 0.0030 on both halves -> the line is too weak, NT2 not run"
    pack; decide "stage NT done (stopped after NT1): ${#stems[@]} runs packed in results_l4_nt.zip"; exit 0
  fi
  decide "stop rule not met (exit $weak) -> NT2"
else
  decide "WARNING: no stage-Y control of seed 0 in $OUT - the stop rule is skipped (the probe reads the laptop copy)"
fi

for s in $MORE; do run "$CHOSEN" "$s"; done
pack
decide "stage NT done: chosen arm '$CHOSEN', ${#stems[@]} runs packed in results_l4_nt.zip"
