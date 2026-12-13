#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; SRC=artifacts_v1_full_neg40
KDW="${GPU_M_KDW:-0.5}"
CV_DAYS="${GPU_M_CV_DAYS:-20708,20709,20710,20713,20714,20715}"
CV_LAG="${GPU_M_CV_LAG:-5}"
PASSES="${GPU_M_PASSES:-24}"
WORKERS="${GPU_EXTRA_WORKERS:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}"
PT=tower_pd0.3_aux0.5
K3=("$OUT/NN_Kt4_ep6_b_hist_xsp-st-v5_ple_${PT}_kd0.5_n22rel_wa_s0_last.pt" "$OUT/NN_Kt4_ep6_b_hist_xsp-st-v5_${PT}_kd0.5_n22rel_wa_s0_last.pt"
    "$OUT/NN_Kt4_ep6_b_hist_xsp-st-v5_${PT}_kd0.5_n22rel_wa_s1_last.pt")

fail=0
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: rebuild the neg40 stores first (feeds_train: NEG40_TRAIN=0 NEG40_DROP_TRAIN_FEATURES=1 scripts/gpu_neg40.sh, ~2 h CPU; the same seed gives the same store - the teacher and block fingerprints check it)"; fail=1; }
done
[ -f "$OUT/teacher_n22rel_train.npy" ] || { echo "no $OUT/teacher_n22rel_train.npy (stage B)"; fail=1; }
for m in "${K3[@]}"; do [ -f "$m" ] || { echo "missing K3 member $m (stage K)"; fail=1; }; done
$AR --config $C extra-build --help | grep -q -- "--cv-days" || { echo "extra-build has no --kind cv: unpack the stage-M code"; fail=1; }
$AR --config $C cv-layer --help >/dev/null 2>&1 || { echo "no cv-layer command: unpack the stage-M code"; fail=1; }
$AR --config $C nn-teacher --help | grep -q -- "--add-term" || { echo "nn-teacher has no --add-term: unpack the stage-M code"; fail=1; }
$AR --config $C nn-gate --help | grep -q -- "--halves" || { echo "nn-gate has no --halves: unpack the stage-M code"; fail=1; }
.venv/bin/python -I -c "import scipy.optimize" 2>/dev/null || { echo "scipy missing in .venv (cv-layer): uv pip install scipy"; fail=1; }
[ "$fail" -eq 0 ] || { echo "[$(ts)] stage M pre-check failed - nothing started"; exit 1; }
need_free_gb 15 || exit 1
echo "[$(ts)] stage M: cv days $CV_DAYS lag $CV_LAG passes $PASSES | KD weight $KDW | free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"

X=$OUT/extra_src
for b in sp st v5; do
  if npz_ok "$OUT/xext_train_$b.npz" && npz_ok "$OUT/xext_val_$b.npz" && npz_ok "$OUT/xext_test_$b.npz"; then continue; fi
  echo "[$(ts)] block $b missing: rebuilding it (stage K recipe)"
  case $b in
    sp) for s in train val test; do step "m_build_sp_$s" $AR --config $C extra-build --kind sp --split $s || exit 1; done
        step "m_encode_sp" $AR --config $C nn-extra-encode --name sp --source train=$X/sp_train --source val=$X/sp_val --source test=$X/sp_test --drop-sources || exit 1 ;;
    st) for s in train val test; do step "m_build_st_$s" $AR --config $C extra-build --kind st --split $s || exit 1; done
        step "m_encode_st" $AR --config $C nn-extra-encode --name st --source train=$X/st_train --source val=$X/st_val --source test=$X/st_test --drop-sources || exit 1 ;;
    v5) step "m_build_v5_train" $AR --config $C extra-build --kind v5 --split train --from-artifacts $SRC --workers "$WORKERS" || exit 1
        for s in val test; do step "m_build_v5_$s" $AR --config $C extra-build --kind v5 --split $s --workers "$WORKERS" || exit 1; done
        step "m_encode_v5" $AR --config $C nn-extra-encode --name v5 --source train=$X/v5_train --source val=$X/v5_val --source test=$X/v5_test --drop-sources || exit 1 ;;
  esac
done
if npz_ok "$OUT/xext_train_cv.npz" && npz_ok "$OUT/xext_val_cv.npz" && npz_ok "$OUT/xext_test_cv.npz" && [ -f "$OUT/cv_layer_k3cv.json" ] \
   && [ -f "$OUT/teacher_k3cv_train.npy" ]; then
  echo "[$(ts)] cv block, layer and teacher k3cv exist: M0 skipped"
else
  for s in val test; do step "m_build_cv_$s" $AR --config $C extra-build --kind cv --split $s || exit 1; done
  step "m_build_cv_train" $AR --config $C extra-build --kind cv --split train --cv-days "$CV_DAYS" --cv-lag "$CV_LAG" --cv-passes "$PASSES" || exit 1
  step "m_encode_cv" $AR --config $C nn-extra-encode --name cv --source train=$X/cv_train --source val=$X/cv_val --source test=$X/cv_test || exit 1
  MODELS=(); for m in "${K3[@]}"; do MODELS+=(--model "$m"); done
  step "m_teacher_k3" $AR --config $C nn-teacher --name k3 --target relevance "${MODELS[@]}" --split val --split train || exit 1
  step "m_cv_layer" $AR --config $C cv-layer --teacher k3 --name k3cv --form v10 --source val=$X/cv_val --source train=$X/cv_train || exit 1
  step "m_teacher_k3cv" $AR --config $C nn-teacher --name k3cv --target relevance "${MODELS[@]}" --split val --split train \
       --add-term val=$X/term_k3cv_val --add-term train=$X/term_k3cv_train || exit 1
  rm -rf "$X/cv_train" "$X/term_k3cv_train"
fi
mkdir -p logs; : > logs/m_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/m_decisions.txt; }
LAYER_B=$(.venv/bin/python -I -c "import json,sys; print(json.load(open(sys.argv[1]))['gain']['val_b'])" "$OUT/cv_layer_k3cv.json")
decide "cv layer on teacher k3: val-B gain $LAYER_B (fitted on val-A-ft)"
if .venv/bin/python -I -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 0.0005 else 1)" "$LAYER_B"; then :; else
  [ -z "${GPU_M_FORCE:-}" ] && { decide "the layer does not help the teacher on val-B (< +0.0005): something is broken - stop"; exit 1; }
fi
need_free_gb 5 || exit 1
[ "${GPU_M_STOP_AFTER:-}" = M0 ] && { decide "stopped after M0 (GPU_M_STOP_AFTER)"; exit 0; }

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)
stems=()
run() {
  local label=$1 seed=$2 ep=$3 num=$4 teacher=$5 kdw=$6; shift 6
  local numarg=() numtag="" xs=()
  [ "$num" = ple ] && { numarg=(--num-emb ple); numtag=_ple; }
  for b in "$@"; do xs+=(--extra "$b"); done
  local stem="${label}_b_hist_x$(echo "$@" | tr ' ' '-')${numtag}_${PT}_kd${kdw}_${teacher}_wa_s${seed}"
  step "m_${label}_x$(echo "$@" | tr ' ' '-')${numtag}_${teacher}_s${seed}" $AR --config $C nn-train --label "$label" --seed "$seed" --epochs "$ep" \
       "${numarg[@]}" "${POS[@]}" --teacher "$teacher" --kd-weight "$kdw" "${xs[@]}" && stems+=("$stem")
  LAST_STEM=$stem
}
finish() {
  scripts/pack_results.sh l4_m "${stems[@]}"
  .venv/bin/python -I - "$OUT" <<'PY'
import sys
from pathlib import Path
import numpy as np, polars as pl
out = Path(sys.argv[1])
with np.load(out / "feeds_val.npz") as z:
    fid, off, iid = z["feed_id"].astype(np.int64), z["offsets"], z["item_id"].astype(np.int64)
for name in ("k3", "k3cv"):
    p = out / f"teacher_{name}_val.npy"
    if p.exists():
        pl.DataFrame({"feed_id": np.repeat(fid, np.diff(off)), "item_id": iid, "score": np.load(p)}).write_parquet(out / f"teacher_{name}_val.parquet")
PY
  zip -qj results_l4_m.zip $OUT/xext_cv.json $OUT/cv_layer_k3cv.json $OUT/teacher_k3_val.parquet $OUT/teacher_k3_val.json \
       $OUT/teacher_k3cv_val.parquet $OUT/teacher_k3cv_val.json $OUT/teacher_k3_train.json $OUT/teacher_k3cv_train.json logs/m_decisions.txt 2>/dev/null
  echo "[$(ts)] stage M done: $1"
  exit 0
}
gate() { local name=$1; shift; $AR --config $C nn-gate --name "$name" --halves B "$@" --min-gain 0.0005 | tee -a logs/m_decisions.txt; return "${PIPESTATUS[0]}"; }

for s in 0 1; do
  run NN_Mt4_ep4 $s 4 ple n22rel 0.5 sp st;  D[$s]=$LAST_STEM
  run NN_Mt4_ep4 $s 4 ple k3cv "$KDW" sp st cv; B[$s]=$LAST_STEM
done
run NN_Mt4_ep4 0 4 ple n22rel 0.5 sp st cv; A0=$LAST_STEM
run NN_Mt4_ep4 0 4 ple k3cv "$KDW" sp st;  C0=$LAST_STEM
gate M1_stageM --treat "${B[0]}_last" --treat "${B[1]}_last" --control "${D[0]}_last" --control "${D[1]}_last"; g=$?
gate M1_input_alone --treat "${A0}_last" --control "${D[0]}_last" >/dev/null || true
gate M1_teacher_alone --treat "${C0}_last" --control "${D[0]}_last" >/dev/null || true
if [ "$g" -ne 0 ] && [ -z "${GPU_M_FORCE:-}" ]; then decide "gate M1 not passed (exit $g): stage M gives no usable gain over the control - stop"; finish "stopped after M1"; fi
decide "gate M1 exit $g$( [ "$g" -ne 0 ] && echo ' (forced on)'): final students with recipe B (sp+st+cv, teacher k3cv, KD $KDW)"
[ "${GPU_M_STOP_AFTER:-}" = M1 ] && finish "stopped after M1 (GPU_M_STOP_AFTER)"

run NN_Mt4_ep6 0 6 ple k3cv "$KDW" sp st cv
run NN_Mt4_ep6 0 6 linear k3cv "$KDW" sp st cv
run NN_Mt4_ep6 1 6 linear k3cv "$KDW" sp st cv
finish "all phases"
