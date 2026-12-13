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
PT=tower_pd0.3_aux0.5; NT="NN_NTt4_ep4_b_hist_xsp-st-cv-fm_ple_${PT}"
W="${GPU_VA_WEIGHTS-last}"; SUF="${W:+_$W}"
LR="${GPU_VA_LR:-1e-5}"; EP="${GPU_VA_EPOCHS:-1}"; RP="${GPU_VA_REPLAY:-30000}"; DAYS="${GPU_VA_DAYS:-3}"; SEED="${GPU_VA_SEED:-0}"
TAG="${GPU_VA_TAG:-va}"
DEC=logs/va_decisions.txt
PY=".venv/bin/python"
decide() { if [ "$DRY" = 1 ]; then echo "DRY decision: $*"; else echo "[$(ts)] $*" | tee -a "$DEC"; fi; }
gate() {
  if [ "$DRY" = 1 ]; then echo "DRY >>> gate: $AR --config $C nn-gate --name $*"; return 0; fi
  $AR --config $C nn-gate --name "$@" 2>&1 | tee -a "$DEC"; return "${PIPESTATUS[0]}"
}
held_line() {
  $PY -I - "$1" <<'PYEOF'
import json, sys
j = json.load(open(sys.argv[1]))
e, r = j["epochs"][-1], j["finetune"].get("replay", {})
held = (f"held-out {e['heldout'] - e['delta']:.5f} -> {e['heldout']:.5f}, paired {e['delta']:+.5f} +- {e['delta_se']:.5f}"
        if "heldout" in e else "no held-out half")
print(f"{held} | val loss {e['loss']}, replay loss {e.get('replay_loss')} | replay {r.get('feeds')} feeds of days {r.get('days')}, "
      f"not replayed {r.get('not_replayed')}")
PYEOF
}
oof() {
  $PY -I - "$1" "$2" "$3" <<'PYEOF'
import sys
import polars as pl
a, b = pl.read_parquet(sys.argv[1]), pl.read_parquet(sys.argv[2])
if set(a["feed_id"].unique()) & set(b["feed_id"].unique()):
    sys.exit("the held-out halves overlap: not an out-of-fold pair")
both = pl.concat([a, b]).sort("feed_id", maintain_order=True)
both.write_parquet(sys.argv[3])
print(f"out-of-fold: {both.height:,} rows, {both['feed_id'].n_unique():,} feeds -> {sys.argv[3]}")
PYEOF
}

DEFAULT=(); for s in 0 1 2; do DEFAULT+=("${NT}_wa_s$s"); done; for s in 0 1 2; do DEFAULT+=("${NT}_rc0.2vt_wa_s$s"); done
STEMS=()
if [ -n "${GPU_VA_STEMS:-}" ]; then
  for st in $GPU_VA_STEMS; do STEMS+=("$st"); done
else
  for st in "${DEFAULT[@]}"; do
    if [ -f "$OUT/${st}${SUF}.pt" ] || [ "$DRY" = 1 ]; then STEMS+=("$st"); else echo "[$(ts)] default student $st${SUF}.pt is not here - skipped"; fi
  done
fi

case "$TAG" in ""|*[!a-z0-9]*) echo "GPU_VA_TAG must be lower-case letters / digits, got '$TAG'"; exit 1 ;; esac
case "$EP" in [1-9]) ;; *) echo "GPU_VA_EPOCHS must be 1..9, got '$EP'"; exit 1 ;; esac
case "$RP" in ""|0*|*[!0-9]*) echo "GPU_VA_REPLAY must be a positive number of feeds, got '$RP' (the val-only recipe is not this stage)"; exit 1 ;; esac
case "$DAYS" in [1-9]|1[0-4]) ;; *) echo "GPU_VA_DAYS must be 1..14, got '$DAYS'"; exit 1 ;; esac
case "$SEED" in ""|*[!0-9]*) echo "GPU_VA_SEED must be a number, got '$SEED'"; exit 1 ;; esac
[ ${#STEMS[@]} -gt 0 ] || { echo "[$(ts)] stage VA: no student to adapt (GPU_VA_STEMS, or the stage-NT students in $OUT) - nothing started"; exit 1; }
blocks_of() { echo "$1" | sed -n 's/.*_x\([a-z0-9-]*\)_.*/\1/p' | tr '-' ' '; }
NPZ=()
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do NPZ+=("$OUT/$f.npz"); done
for b in $(for st in "${STEMS[@]}"; do blocks_of "$st"; done | tr ' ' '\n' | sort -u); do
  for sp in train val test; do NPZ+=("$OUT/xext_${sp}_${b}.npz"); done
done
if [ "$DRY" = 1 ]; then
  echo "DRY pre-check (not run): ${#NPZ[@]} npz files open ($(printf '%s ' "${NPZ[@]##*/}")), every <stem>${SUF}.pt exists,"
  echo "DRY     nn-finetune --help has --replay-feeds / --replay-last-days / --warmup-share, nn-gate exists, free disk >= ${GPU_VA_MIN_FREE_GB:-3} GB"
else
  fail=0
  for f in "${NPZ[@]}"; do npz_ok "$f" || { echo "missing or broken $f"; fail=1; }; done
  for st in "${STEMS[@]}"; do [ -f "$OUT/${st}${SUF}.pt" ] || { echo "missing checkpoint $OUT/${st}${SUF}.pt"; fail=1; }; done
  help=$($AR --config $C nn-finetune --help 2>&1)
  for o in --replay-feeds --replay-last-days --warmup-share; do echo "$help" | grep -q -- "$o" || { echo "nn-finetune has no $o: unpack the stage-VA code"; fail=1; }; done
  $AR --config $C nn-gate --help >/dev/null 2>&1 || { echo "no nn-gate command"; fail=1; }
  [ "$fail" -eq 0 ] || { echo "[$(ts)] stage VA pre-check failed - nothing started"; exit 1; }
  need_free_gb "${GPU_VA_MIN_FREE_GB:-3}" || exit 1
  mkdir -p logs
fi
decide "stage VA: ${#STEMS[@]} students (weights '${W:-main}') x val-a / val-b / all | lr $LR, $EP epoch(s), replay $RP train feeds of the last $DAYS days, seed $SEED | labels <stem>${SUF}_${TAG}-<mode>"
for st in "${STEMS[@]}"; do case "$st" in *_kd[0-9]*) decide "WARNING: $st was trained with a teacher - the replay batches drop its teacher term (the recipe is meant for teacher-less students)" ;; esac; done

RECIPE=(--lr "$LR" --epochs "$EP" --replay-feeds "$RP" --replay-last-days "$DAYS" --seed "$SEED")
packs=(); tr=(); ct=(); n=0; k=0
for st in "${STEMS[@]}"; do
  base="${st}${SUF}"; k=$((k + 1)); done_modes=0
  for mode in val-a val-b all; do
    label="${base}_${TAG}-${mode#val-}"
    if [ "$DRY" != 1 ] && [ -f "$OUT/${label}_log.json" ] && [ -f "$OUT/${label}_test.parquet" ]; then
      decide "$label: already adapted (log and test scores exist) - not rerun"; packs+=("$label"); done_modes=$((done_modes + 1)); continue
    fi
    if step "va${k}_${mode#val-}" $AR --config $C nn-finetune --model "$OUT/${base}.pt" --on "$mode" "${RECIPE[@]}" --label "$label"; then
      [ "$DRY" = 1 ] && continue
      if [ -f "$OUT/${label}_test.parquet" ] && [ -f "$OUT/${label}_log.json" ]; then
        packs+=("$label"); done_modes=$((done_modes + 1))
        decide "$label: $(held_line "$OUT/${label}_log.json" 2>&1)"
      else
        decide "WARNING: $label finished without its test scores / log"
      fi
    else
      decide "WARNING: $label failed (see >>> / <<< above)"
    fi
  done
  a="$OUT/${base}_${TAG}-a_heldout_val.parquet"; b="$OUT/${base}_${TAG}-b_heldout_val.parquet"; t="$OUT/${base}_${TAG}-all_test.parquet"
  if [ "$DRY" = 1 ]; then
    echo "DRY >>> oof: ${a##*/} + ${b##*/} -> ${base}_${TAG}_val.parquet (out-of-fold); cp ${t##*/} -> ${base}_${TAG}_test.parquet"
    gate "VA-$k" --treat "${base}_${TAG}" --control "$base" --min-gain 0.0005
    continue
  fi
  if [ "$done_modes" -eq 3 ] && [ -f "$a" ] && [ -f "$b" ] && [ -f "$t" ]; then
    if oof "$a" "$b" "$OUT/${base}_${TAG}_val.parquet" && cp "$t" "$OUT/${base}_${TAG}_test.parquet"; then
      packs+=("${base}_${TAG}")
      gate "VA-$k" --treat "${base}_${TAG}" --control "$base" --min-gain 0.0005; g=$?
      decide "$base: out-of-fold val scores -> ${base}_${TAG}_val.parquet, all-val test scores -> ${base}_${TAG}_test.parquet | nn-gate adapted vs checkpoint exit $g (0 pass; information)"
      tr+=(--treat "${base}_${TAG}"); ct+=(--control "$base"); n=$((n + 1))
    else
      decide "WARNING: $base: the out-of-fold file could not be written"
    fi
  else
    decide "WARNING: $base: $done_modes of 3 runs finished - no out-of-fold file, no gate"
  fi
done
if [ "$DRY" = 1 ]; then
  echo "DRY >>> gate (all students): $AR --config $C nn-gate --name VA-all --min-gain 0.0005 --treat <base>_${TAG} ... --control <base> ..."
  echo "DRY: pack would be scripts/pack_results.sh l4_va <the labels above and <base>_${TAG}> + $DEC; nothing was run"; exit 0
fi
if [ "$n" -ge 2 ]; then
  gate VA-all --min-gain 0.0005 "${tr[@]}" "${ct[@]}"; g=$?
  decide "all $n students: nn-gate adapted (out-of-fold) vs checkpoint exit $g (0 = mean of halves >= +0.0005 and no negative half; information)"
fi
if [ ${#packs[@]} -gt 0 ]; then scripts/pack_results.sh l4_va "${packs[@]}"; fi
decide "stage VA done: $n of ${#STEMS[@]} students adapted, ${#packs[@]} labels packed in results_l4_va.zip; free disk $(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}') GB"
zip -qj results_l4_va.zip "$DEC" 2>/dev/null
