#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
SEEDS="${GPU_FX_SEEDS:-0 1 2}"
ARMS="${GPU_FX_ARMS:-fx fxt}"
TEACHER_FM=k3cvfm
MD="${GPU_FX_MODELS:-../fm_fx_models}"
WORKERS="${GPU_FX_WORKERS:-6}"
REBUILD="${GPU_FX_REBUILD:-0}"
STOP="${GPU_FX_STOP_AFTER:-}"
PT=tower_pd0.3_aux0.5
BASE_X="b_hist_xsp-st-cv"

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz"; fail=1; }; done
for b in sp st cv; do for s in train val test; do npz_ok "$OUT/xext_${s}_${b}.npz" || { echo "missing $OUT/xext_${s}_${b}.npz"; fail=1; }; done; done
[ -f "$OUT/teacher_k3cv_train.npy" ] || { echo "no $OUT/teacher_k3cv_train.npy"; fail=1; }
[ -f "$OUT/teacher_k3cv_val.npy" ] || { echo "no $OUT/teacher_k3cv_val.npy (the fm layer of the teacher is fitted over it)"; fail=1; }
.venv/bin/python -c "import avito_ranker.extras.teacher_term" 2>/dev/null || { echo "no extras/teacher_term.py: unpack the stage-FX code"; fail=1; }
for a in $ARMS; do case $a in fx|fxt) ;; *) echo "bad arm $a (fx | fxt)"; fail=1 ;; esac; done
for k in 0 1 2; do [ -f "$MD/f$k/fm_A.txt" ] && [ -f "$MD/f$k/fm_B.txt" ] || { echo "no fold model $MD/f$k (fm_A.txt, fm_B.txt)"; fail=1; }; done
$AR --config $C fm-inputs --help >/dev/null 2>&1 || { echo "no fm-inputs command: unpack the stage-FX code"; fail=1; }
for s in $SEEDS; do case $s in [0-9]) ;; *) echo "bad seed $s"; fail=1 ;; esac; done
case $STOP in ''|FX0) ;; *) echo "GPU_FX_STOP_AFTER must be FX0"; fail=1 ;; esac
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage FX pre-check failed - nothing started"; exit 1; }
need_free_gb "${GPU_FX_MIN_FREE_GB:-3}" || exit 1
mkdir -p logs; : > logs/fx_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/fx_decisions.txt; }
decide "stage FX: arms $ARMS | seeds $SEEDS | fold models $MD | workers $WORKERS | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

need_t=0; case " $ARMS " in *" fxt "*) [ -f "$OUT/teacher_${TEACHER_FM}_train.npy" ] && [ -f "$OUT/teacher_${TEACHER_FM}_train.json" ] || need_t=1 ;; esac
if [ "$REBUILD" = 1 ] || [ "$need_t" = 1 ] || ! npz_ok "$OUT/xext_train_fm.npz" || ! npz_ok "$OUT/xext_val_fm.npz" || ! npz_ok "$OUT/xext_test_fm.npz"; then
  SRC=$OUT/extra_src_fm
  step "fx_inputs" $AR --config $C fm-inputs --models "$MD/f0,$MD/f1,$MD/f2" --out "$SRC" --workers "$WORKERS" \
    || { decide "FX0 fm-inputs failed - stop"; exit 1; }
  cp "$SRC/fx.json" logs/fx_inputs.json
  SAN=$(.venv/bin/python -I -c "
import json, sys
m = json.load(open(sys.argv[1])); c = [m[s]['covered'] for s in ('train', 'val', 'test')]
print(f\"rows train {m['train']['rows']:,} / val {m['val']['rows']:,} / test {m['test']['rows']:,}; later show readable \"
      f\"{c[0]:.1%} / {c[1]:.1%} / {c[2]:.1%}; adj sd {m['train']['adj_sd']:.3f} / {m['val']['adj_sd']:.3f} / {m['test']['adj_sd']:.3f}\")
sys.exit(0 if max(c) <= 2 * min(c) and min(c) > 0.02 else 1)" "$SRC/fx.json" 2>&1)
  san_rc=$?
  decide "FX0: $SAN"
  [ "$san_rc" -eq 0 ] || { decide "FX0 sanity FAILED (coverage of the splits not within 2x) - stop"; exit 1; }
  case " $ARMS " in *" fxt "*)
    step "fx_teacher" .venv/bin/python -m avito_ranker.extras.teacher_term --config $C --base k3cv --name $TEACHER_FM \
      --source "val=$SRC/val" --source "train=$SRC/train" || { decide "FX0 teacher term failed - stop"; exit 1; }
    cp "$OUT/fm_layer_${TEACHER_FM}.json" logs/fx_teacher.json
    decide "FX0 teacher $TEACHER_FM: $(.venv/bin/python -I -c "
import json, sys
m = json.load(open(sys.argv[1])); g = m['gain']
print(f\"weights {[round(v, 4) for v in m['weights']]}; teacher NDCG gain val-A-ft {g['val_a_ft_in_sample']:+.5f} (in-sample), val-B {g['val_b']:+.5f} +- {g['val_b_se']:.5f}; train term mean |.| {m['splits']['train']['mean_abs']:.4f}\")" "$OUT/fm_layer_${TEACHER_FM}.json" 2>&1)" ;;
  esac
  step "fx_encode" $AR --config $C nn-extra-encode --name fm --source "train=$SRC/train" --source "val=$SRC/val" --source "test=$SRC/test" \
    --drop-sources || { decide "FX0 nn-extra-encode failed - stop"; exit 1; }
else
  decide "FX0: xext_{train,val,test}_fm.npz (and the teacher $TEACHER_FM if needed) present - kept (GPU_FX_REBUILD=1 rebuilds)"
fi
[ "$STOP" = FX0 ] && { decide "stop after FX0"; zip -qj results_l4_fx.zip logs/fx_inputs.json logs/fx_teacher.json logs/fx_decisions.txt 2>/dev/null; exit 0; }

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
RECIPE=(--num-emb ple "${POS[@]}" --kd-weight 0.5 --extra sp --extra st --extra cv)
stems=()
run() {
  local name=$1 stem=$2 s=$3; shift 3
  if step "$name" $AR --config $C nn-train --seed "$s" "${RECIPE[@]}" "$@"; then
    if [ -f "$OUT/${stem}_last_val.parquet" ]; then stems+=("$stem"); else decide "WARNING: $name finished without ${stem}_last_val.parquet"; fi
  else
    decide "WARNING: $name failed (see >>> / <<< above)"
  fi
}
yctrl() { echo "NN_Yt4_ep4_${BASE_X}_ple_${PT}_kd0.5_k3cv_wa_s$1"; }
teacher_of() { case $1 in fx) echo k3cv ;; fxt) echo $TEACHER_FM ;; esac; }
treat() { echo "NN_FXt4_ep4_b_hist_xsp-st-cv-fm_ple_${PT}_kd0.5_$(teacher_of "$1")_wa_s$2"; }   # treat <arm> <seed>
declare -A TR CT
for s in $SEEDS; do                      # seed-major: a stopped stage still leaves complete seeds of both arms
  [ -f "$OUT/$(yctrl "$s")_last_val.parquet" ] || decide "WARNING: seed $s has no stage-Y control in $OUT (the probe reads the laptop copy)"
  for a in $ARMS; do
    run "${a}_s$s" "$(treat "$a" "$s")" "$s" --label NN_FXt4_ep4 --epochs 4 --extra fm --teacher "$(teacher_of "$a")"
    [ -f "$OUT/$(treat "$a" "$s")_last_val.parquet" ] && [ -f "$OUT/$(yctrl "$s")_last_val.parquet" ] \
      && { TR[$a]+=" --treat $(treat "$a" "$s")_last"; CT[$a]+=" --control $(yctrl "$s")_last"; }
  done
done
for a in $ARMS; do
  [ -n "${TR[$a]:-}" ] || continue
  $AR --config $C nn-gate --name "FX1-$a" --halves B ${TR[$a]} ${CT[$a]} --min-gain 0.0004 | tee -a logs/fx_decisions.txt
  decide "gate FX1-$a exit ${PIPESTATUS[0]} - information only; stage_fx_probe.py decides"
done
scripts/pack_results.sh l4_fx "${stems[@]}"
zip -qj results_l4_fx.zip logs/fx_decisions.txt logs/fx_inputs.json logs/fx_teacher.json "$OUT/fm_layer_${TEACHER_FM}.json" 2>/dev/null
decide "stage FX done: ${#stems[@]} runs packed in results_l4_fx.zip"
