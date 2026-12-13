#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${GPU_FV2_SEEDS:-0 1 2}"
MD="$(cd "${GPU_FV2_MODELS:-../fm2_fx_models}" 2>/dev/null && pwd)"
CODE="$(cd "${GPU_FV2_CODE:-../fm2-code}" 2>/dev/null && pwd)"
WORKERS="${GPU_FV2_WORKERS:-3}"
DATA="$(cd ../files/competition 2>/dev/null && pwd)"
PT=tower_pd0.3_aux0.5
FM2PY() { PYTHONPATH="$CODE" PYTHONSAFEPATH=1 POLARS_MAX_THREADS=4 .venv/bin/python -u "$CODE/scripts/fm2.py" "$@"; }

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }; done
for b in sp st cv; do for s in train val test; do npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing $OUT/xext_${s}_${b}.npz"; fail=1; }; done; done
for t in st_c2 st_c5 cv_c2 cv_c5; do npz_ok "$OUT/xext_val_${t}.npz" || { echo "missing aged block $OUT/xext_val_${t}.npz"; fail=1; }; done
[ -f "$OUT/teacher_k3cv_train.npy" ] || { echo "no $OUT/teacher_k3cv_train.npy"; fail=1; }
[ -n "$MD" ] && for k in 0 1 2; do [ -f "$MD/f$k/fm_A.txt" ] && [ -f "$MD/f$k/fm_B.txt" ] || { echo "no v2 fold model $MD/f$k"; fail=1; }; done || { echo "no fold models folder"; fail=1; }
[ -n "$CODE" ] && [ -f "$CODE/avito_ranker/future_hist.py" ] && [ -f "$CODE/scripts/fm2.py" ] || { echo "no future-model v2 code in ${CODE:-?}"; fail=1; }
[ -n "$DATA" ] && [ -d "$DATA/train/impressions" ] || { echo "no competition data"; fail=1; }
PYTHONPATH="$CODE" PYTHONSAFEPATH=1 .venv/bin/python -c "import avito_ranker.future_hist as H, sys; sys.exit(0 if H.__file__.startswith('$CODE/') else 1)" \
  || { echo "the v2 code is not the one imported"; fail=1; }
$AR --config $C rescore --help 2>/dev/null | grep -q -- "--extra-tag" || { echo "rescore has no --extra-tag"; fail=1; }
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage FV2 pre-check failed - nothing started"; exit 1; }
mkdir -p logs; touch logs/fv2_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/fv2_decisions.txt; }
decide "stage FV2: seeds $SEEDS | fold models $MD | code $CODE | workers $WORKERS | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

if ! npz_ok "$OUT/xext_train_fm2.npz" || ! npz_ok "$OUT/xext_val_fm2.npz" || ! npz_ok "$OUT/xext_test_fm2.npz"; then
  need_free_gb "${GPU_FV2_MIN_FREE_GB:-2.6}" || { decide "FV2-0: not enough disk - stop"; exit 1; }
  SRC=$OUT/extra_src_fm2; mkdir -p "$SRC"
  KEYS=$SRC/train_store_keys.parquet
  [ -s "$KEYS" ] || step "fv2_keys" .venv/bin/python -I -c "
import sys; from pathlib import Path; from avito_ranker.future_model import store_keys
print(store_keys(Path(sys.argv[1]), Path(sys.argv[2])), 'store rows')" "$OUT/feeds_train.npz" "$KEYS" || { decide "FV2-0 store keys failed - stop"; exit 1; }
  step "fv2_inputs" FM2PY fx-inputs --data "$DATA" --models "$MD" --keys "$KEYS" --out "$SRC" --workers "$WORKERS" \
    || { decide "FV2-0 fx-inputs failed - stop"; exit 1; }
  rm -f "$KEYS"
  cp "$SRC/fx.json" logs/fv2_inputs.json
  SAN=$(.venv/bin/python -I -c "
import json, sys
m = json.load(open(sys.argv[1])); c = [m[s]['covered'] for s in ('train', 'val', 'test')]
print(f\"rows train {m['train']['rows']:,} / val {m['val']['rows']:,} / test {m['test']['rows']:,}; later show readable \"
      f\"{c[0]:.1%} / {c[1]:.1%} / {c[2]:.1%}; adj sd {m['train']['adj_sd']:.3f} / {m['val']['adj_sd']:.3f} / {m['test']['adj_sd']:.3f}\")
sys.exit(0 if max(c) <= 2 * min(c) and min(c) > 0.02 else 1)" "$SRC/fx.json" 2>&1)
  san_rc=$?
  decide "FV2-0: $SAN"
  [ "$san_rc" -eq 0 ] || { decide "FV2-0 sanity FAILED (coverage of the splits not within 2x) - stop"; exit 1; }
  step "fv2_encode" $AR --config $C nn-extra-encode --name fm2 --source "train=$SRC/train" --source "val=$SRC/val" --source "test=$SRC/test" \
    --drop-sources || { decide "FV2-0 nn-extra-encode failed - stop"; exit 1; }
  rm -rf "$SRC"
else
  decide "FV2-0: xext_{train,val,test}_fm2.npz present - kept"
fi

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
RECIPE=(--num-emb ple "${POS[@]}" --kd-weight 0.5 --extra sp --extra st --extra cv)
stem_of() { echo "NN_FV2t4_ep4_b_hist_xsp-st-cv-fm2_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
stems=()
for s in $SEEDS; do
  st=$(stem_of "$s")
  if [ ! -f "$OUT/${st}_last_val.parquet" ]; then
    step "fv2_s$s" $AR --config $C nn-train --seed "$s" "${RECIPE[@]}" --label NN_FV2t4_ep4 --epochs 4 --extra fm2 --teacher k3cv \
      || decide "WARNING: fv2 seed $s failed (see >>> / <<< above)"
  fi
  if [ -f "$OUT/${st}_last_val.parquet" ] && [ -f "$OUT/${st}_last.pt" ]; then
    stems+=("$st")
    for tag in own c2 c5; do
      [ -s "$OUT/${st}_last_${tag}_val.parquet" ] && continue
      if [ "$tag" = own ]; then extra=(); else extra=(--extra-tag "$tag"); fi
      step "fv2_s${s}_${tag}" $AR --config $C rescore --model "$OUT/${st}_last.pt" --split val --label "${st}_last_${tag}" "${extra[@]}" \
        || decide "WARNING: aged rescore $tag of seed $s failed"
    done
    decide "seed $s: trained, rescored own / c2 / c5"
  else
    decide "WARNING: seed $s has no ${st}_last_val.parquet / _last.pt"
  fi
done
if [ ${#stems[@]} -gt 0 ]; then
  ctl=""; tr=""
  for s in $SEEDS; do
    fx="NN_FXt4_ep4_b_hist_xsp-st-cv-fm_ple_${PT}_kd0.5_k3cv_wa_s$s"
    [ -f "$OUT/$(stem_of "$s")_last_val.parquet" ] && [ -f "$OUT/${fx}_last_val.parquet" ] && { tr+=" --treat $(stem_of "$s")_last"; ctl+=" --control ${fx}_last"; }
  done
  if [ -n "$tr" ]; then
    $AR --config $C nn-gate --name "FV2-vs-fx" --halves B $tr $ctl --min-gain 0.0004 | tee -a logs/fv2_decisions.txt
    decide "gate FV2 vs fx (v1 input, same seeds) - information only; the laptop probe decides"
  else
    decide "gate FV2 vs fx skipped: the fx students' val scores are not on the L4 (the laptop holds them)"
  fi
fi
scripts/pack_results.sh l4_fv2 "${stems[@]}"
zip -qj results_l4_fv2.zip logs/fv2_decisions.txt logs/fv2_inputs.json 2>/dev/null
sha256sum results_l4_fv2.zip | cut -d' ' -f1 > results_l4_fv2.zip.sha256
decide "stage FV2 done: ${#stems[@]} seeds packed in results_l4_fv2.zip ($(cat results_l4_fv2.zip.sha256))"
