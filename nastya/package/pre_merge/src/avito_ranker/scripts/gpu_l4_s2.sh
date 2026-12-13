#!/usr/bin/env bash
DRY="${DRY:-0}"
if [ "$DRY" = 1 ]; then
  cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
  AR=".venv/bin/avito-ranker"; ts() { date '+%F %T'; }
  step() { local name="$1"; shift; echo "DRY >>> $name: $*"; return 0; }
else
  source "$(dirname "$0")/_common.sh"
fi
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${GPU_S2_SEEDS:-0 1}"
BLK="${GPU_S2_BLOCK:-s2}"
PT=tower_pd0.3_aux0.5
DEC=logs/s2_decisions.txt
decide() { if [ "$DRY" = 1 ]; then echo "DRY decision: $*"; else echo "[$(ts)] $*" | tee -a "$DEC"; fi; }
gate() {
  if [ "$DRY" = 1 ]; then echo "DRY >>> gate: $AR --config $C nn-gate --name $*"; return 0; fi
  $AR --config $C nn-gate --name "$@" 2>&1 | tee -a "$DEC"; return "${PIPESTATUS[0]}"
}

nt_ctrl() { echo "NN_NTt4_ep4_b_hist_xsp-st-cv-fm_ple_${PT}_wa_s$1"; }
own_ctrl() { echo "NN_S2t4_ep4_b_hist_xsp-st-cv-fm_ple_${PT}_wa_s$1"; }
treat_of() { echo "NN_S2t4_ep4_b_hist_xsp-${BLK}-cv-fm_ple_${PT}_wa_s$1"; }
ctrl_of() { if [ -f "$OUT/$(nt_ctrl "$1")_last_val.parquet" ]; then nt_ctrl "$1"; else own_ctrl "$1"; fi; }

case $BLK in s2|sw) ;; *) echo "GPU_S2_BLOCK must be s2 or sw, got '$BLK'"; exit 1 ;; esac
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s in GPU_S2_SEEDS (0..9)"; exit 1 ;; esac; done
[ -n "$SEEDS" ] || { echo "GPU_S2_SEEDS is empty"; exit 1; }
NPZ=()
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do NPZ+=("$OUT/$f.npz"); done
for b in sp st cv fm "$BLK"; do for sp in train val test; do NPZ+=("$OUT/xext_${sp}_${b}.npz"); done; done
OPTS=(--extra --num-emb --pos-mode --pos-dropout --aux-weight --ema-decay)
if [ "$DRY" = 1 ]; then
  echo "DRY pre-check (not run): ${#NPZ[@]} npz files open ($(printf '%s ' "${NPZ[@]##*/}")), $OUT/xext_${BLK}.json lists the column win,"
  echo "DRY     nn-train --help has ${OPTS[*]}, nn-gate exists, free disk >= ${GPU_S2_MIN_FREE_GB:-2} GB"
else
  fail=0
  for f in "${NPZ[@]}"; do npz_ok "$f" || { echo "missing or broken $f"; fail=1; }; done
  grep -q '"win"' "$OUT/xext_${BLK}.json" 2>/dev/null || { echo "$OUT/xext_${BLK}.json is missing or has no column win: build the block (header of this script)"; fail=1; }
  help=$($AR --config $C nn-train --help 2>&1)
  for o in "${OPTS[@]}"; do echo "$help" | grep -q -- "$o" || { echo "nn-train has no $o"; fail=1; }; done
  $AR --config $C nn-gate --help >/dev/null 2>&1 || { echo "no nn-gate command"; fail=1; }
  [ "$fail" -eq 0 ] || { echo "[$(ts)] stage S2 pre-check failed - nothing started"; exit 1; }
  need_free_gb "${GPU_S2_MIN_FREE_GB:-2}" || exit 1
  mkdir -p logs
fi
decide "stage S2: block $BLK instead of st on the stage-NT control recipe, seeds '$SEEDS'$([ "$DRY" = 1 ] || echo " | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB")"
if [ "$BLK" = s2 ] && [ "${GPU_S2_GATE:-1}" = 1 ]; then
  if [ "$DRY" = 1 ]; then echo "DRY >>> s2_gate (when $OUT/extra_src/item_stats/scan.json exists): $AR --config $C s2-gate"
  elif [ -f "$OUT/extra_src/item_stats/scan.json" ]; then
    $AR --config $C s2-gate 2>&1 | tee -a "$DEC"
    decide "s2-gate exit ${PIPESTATUS[0]} (0 fair, 1 not fair -> the block to trust is sw = st + win, 2 no inputs); information - the pairs run either way"
  else decide "s2-gate skipped: no $OUT/extra_src/item_stats (run it where the block was built)"; fi
fi

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
RECIPE_C=(--num-emb ple "${POS[@]}" --extra sp --extra st --extra cv --extra fm)
RECIPE_T=(--num-emb ple "${POS[@]}" --extra sp --extra "$BLK" --extra cv --extra fm)
stems=()
train() {
  local name=$1 stem=$2 s=$3; shift 3
  if [ -f "$OUT/${stem}_last_val.parquet" ] && [ -f "$OUT/${stem}_last_test.parquet" ]; then
    decide "$name: $stem already has last-weights scores - not retrained"; stems+=("$stem"); return 0
  fi
  if step "$name" $AR --config $C nn-train --seed "$s" "$@" --label NN_S2t4_ep4 --epochs 4; then
    if [ "$DRY" = 1 ]; then echo "DRY     expected stem: $stem"
    elif [ -f "$OUT/${stem}_last_val.parquet" ]; then stems+=("$stem")
    else decide "WARNING: $name finished without ${stem}_last_val.parquet (run naming changed?)"; fi
  else
    decide "WARNING: $name failed (see >>> / <<< above)"
  fi
}
for s in $SEEDS; do
  c=$(ctrl_of "$s")
  if [ "$c" = "$(nt_ctrl "$s")" ]; then decide "seed $s: control = the stage-NT student $c (reused, not retrained, not repacked)"
  else train "s2_ctrl_s$s" "$c" "$s" "${RECIPE_C[@]}"; fi
  train "s2_${BLK}_s$s" "$(treat_of "$s")" "$s" "${RECIPE_T[@]}"
done

tr=(); ct=(); n=0
for s in $SEEDS; do
  t=$(treat_of "$s"); c=$(ctrl_of "$s")
  if [ "$DRY" = 1 ] || { [ -f "$OUT/${t}_last_val.parquet" ] && [ -f "$OUT/${c}_last_val.parquet" ]; }; then
    gate "S2-s$s" --treat "${t}_last" --control "${c}_last" --min-gain 0.0005; g=$?
    [ "$DRY" = 1 ] || decide "seed $s: nn-gate $BLK vs st exit $g (0 pass; information) | treatment $t | control $c"
    tr+=(--treat "${t}_last"); ct+=(--control "${c}_last"); n=$((n + 1))
  else
    decide "seed $s: no pair for the gate (${t}_last_val.parquet or ${c}_last_val.parquet missing)"
  fi
done
if [ "$n" -ge 2 ]; then
  gate S2-all --min-gain 0.0005 "${tr[@]}" "${ct[@]}"; g=$?
  [ "$DRY" = 1 ] || decide "all $n seeds: nn-gate $BLK vs st exit $g (0 = mean of halves >= +0.0005 and no negative half; information - the laptop decides in the key)"
fi
if [ "$DRY" = 1 ]; then
  echo "DRY: pack would be scripts/pack_results.sh l4_s2 <stems trained here> + $OUT/xext_${BLK}.json + $DEC; nothing was run"; exit 0
fi
if [ ${#stems[@]} -gt 0 ]; then scripts/pack_results.sh l4_s2 "${stems[@]}"; fi
decide "stage S2 done: ${#stems[@]} runs packed in results_l4_s2.zip; free disk $(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}') GB"
zip -qj results_l4_s2.zip "$DEC" "$OUT/xext_${BLK}.json" 2>/dev/null
