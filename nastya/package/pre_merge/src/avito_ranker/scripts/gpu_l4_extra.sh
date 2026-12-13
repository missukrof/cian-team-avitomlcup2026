#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; SRC=artifacts_v1_full_neg40
BLOCKS="${GPU_EXTRA_BLOCKS:-sp st v5}"
WORKERS="${GPU_EXTRA_WORKERS:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}"
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run the dataset stage first"; exit 1; }
done
[ -f "$OUT/teacher_n22rel_train.npy" ] || { echo "no teacher n22rel on train: run stage B first"; exit 1; }
$AR --config $C nn-train --help | grep -q -- "--extra" || { echo "nn-train has no --extra: unpack the stage-K code first"; exit 1; }
$AR --config $C nn-gate --help >/dev/null 2>&1 || { echo "no nn-gate command: unpack the stage-K code first"; exit 1; }

for b in $BLOCKS; do
  if npz_ok "$OUT/xext_train_$b.npz" && npz_ok "$OUT/xext_val_$b.npz" && npz_ok "$OUT/xext_test_$b.npz"; then
    echo "[$(ts)] block $b: xext files exist, build skipped"; continue
  fi
  need_free_gb 18 || exit 1
  X=$OUT/extra_src
  case $b in
    sp) for s in train val test; do step "k_build_sp_$s" $AR --config $C extra-build --kind sp --split $s || exit 1; done
        step "k_encode_sp" $AR --config $C nn-extra-encode --name sp --source train=$X/sp_train --source val=$X/sp_val --source test=$X/sp_test \
             --drop-sources || exit 1 ;;
    st) for s in train val test; do step "k_build_st_$s" $AR --config $C extra-build --kind st --split $s || exit 1; done
        step "k_build_st_val_stale" $AR --config $C extra-build --kind st --split val --tag stale || exit 1
        step "k_encode_st" $AR --config $C nn-extra-encode --name st --source train=$X/st_train --source val=$X/st_val --source test=$X/st_test \
             --tagged val:stale=$X/st_val_stale --drop-sources || exit 1 ;;
    v5) step "k_build_v5_train" $AR --config $C extra-build --kind v5 --split train --from-artifacts $SRC --workers "$WORKERS" || exit 1
        for s in val test; do step "k_build_v5_$s" $AR --config $C extra-build --kind v5 --split $s --workers "$WORKERS" || exit 1; done
        step "k_encode_v5" $AR --config $C nn-extra-encode --name v5 --source train=$X/v5_train --source val=$X/v5_val --source test=$X/v5_test \
             --drop-sources || exit 1 ;;
    *) echo "unknown block $b"; exit 1 ;;
  esac
done
echo "[$(ts)] stage K blocks ready: $(ls $OUT/xext_*.npz 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
need_free_gb 3 || exit 1

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995 --teacher n22rel)
PT=tower_pd0.3_aux0.5
ALLX=(); for b in $BLOCKS; do ALLX+=(--extra "$b"); done
ALLTAG=x$(echo $BLOCKS | tr ' ' '-')
stems=(NN_BNEG40t4_ep4_b_hist_ple_${PT}_kd0.5_n22rel_s0 NN_BNEG40_ep4_b_hist_ple_${PT}_kd0.5_n22rel_s1)
stale=()
run() {
  local label=$1 seed=$2 ep=$3 num=$4 kdw=$5 tag=$6; shift 6
  local numarg=() numtag=""
  [ "$num" = ple ] && { numarg=(--num-emb ple); numtag=_ple; }
  local stem="${label}_b_hist_${tag}${numtag}_${PT}_kd${kdw}_n22rel_wa_s${seed}"
  step "extra_${label}_${tag}${numtag}_s${seed}" $AR --config $C nn-train --label "$label" --seed "$seed" --epochs "$ep" "${numarg[@]}" "${POS[@]}" \
       --kd-weight "$kdw" "$@" && stems+=("$stem")
  case "$tag" in *st*) [[ "$tag" != masked* ]] && stale+=("$stem") ;; esac
  LAST_STEM=$stem
}
finish() {
  for stem in "${stale[@]}"; do
    for w in "" _ema0.9995 _last; do
      [ -f "$OUT/$stem$w.pt" ] && step "stale_$stem$w" $AR --config $C rescore --model "$OUT/$stem$w.pt" --split val --extra-tag stale --label "$stem${w}_stale"
    done
  done
  scripts/pack_results.sh l4_extra "${stems[@]}"
  zip -qj results_l4_extra.zip $OUT/xext_*.json logs/k_decisions.txt 2>/dev/null
  echo "[$(ts)] stage K (extra inputs) done: $1"
  exit 0
}
: > logs/k_decisions.txt
decide() { echo "[$(ts)] $*" | tee -a logs/k_decisions.txt; }
gate() { local name=$1; shift; $AR --config $C nn-gate --name "$name" "$@" --min-gain 0.0005 | tee -a logs/k_decisions.txt; return "${PIPESTATUS[0]}"; }

for s in 0 1; do
  run NN_Kt4_ep4 $s 4 ple 0.5 "$ALLTAG" "${ALLX[@]}"; ALL[$s]=$LAST_STEM
  run NN_Kt4m_ep4 $s 4 ple 0.5 "masked_$ALLTAG" "${ALLX[@]}" --mask-features '^x_'; MASK[$s]=$LAST_STEM
done
for r in ${GPU_EXTRA_SINGLE:-}; do
  b=${r%_*}; b=${b%[01]}; s=${r: -1}
  run NN_Kt4_ep4 $s 4 ple 0.5 "x$b" --extra "$b"
done
gate K1_information --treat "${ALL[0]}" --treat "${ALL[1]}" --control "${MASK[0]}" --control "${MASK[1]}"
g1=$?
if [ "$g1" -ne 0 ] && [ -z "${GPU_EXTRA_FORCE:-}" ]; then decide "gate 1 not passed (exit $g1): the blocks carry no usable information - stop"; finish "stopped after K1"; fi
decide "gate 1 exit $g1$( [ "$g1" -ne 0 ] && echo ' (forced on)'): continue with the selection"
[ "${GPU_EXTRA_STOP_AFTER:-}" = K1 ] && finish "stopped after K1 (GPU_EXTRA_STOP_AFTER)"

KEEP=()
for b in $BLOCKS; do
  run "NN_Kt4n${b}_ep4" 0 4 ple 0.5 "masked_$ALLTAG" "${ALLX[@]}" --mask-features "^x_${b}_"
  if gate "K2_drop_$b" --treat "$LAST_STEM" --control "${ALL[0]}"; then
    decide "block $b: the run without it is better by >= 0.0005 - dropped"
  else
    decide "block $b: kept"; KEEP+=("$b")
  fi
done
run NN_Kt4_ep4 0 4 ple 0.25 "$ALLTAG" "${ALLX[@]}"
KDW=0.5
if gate K2_kd0.25 --treat "$LAST_STEM" --control "${ALL[0]}"; then
  KDW=0.25; decide "KD weight 0.25 beats 0.5 by >= 0.0005: the final students use 0.25"
else
  decide "KD weight stays 0.5"
fi
[ ${#KEEP[@]} -eq 0 ] && { decide "no block kept - stop"; finish "stopped after K2"; }
[ "${GPU_EXTRA_STOP_AFTER:-}" = K2 ] && finish "stopped after K2 (GPU_EXTRA_STOP_AFTER)"

FX=(); for b in "${KEEP[@]}"; do FX+=(--extra "$b"); done
FTAG=x$(echo "${KEEP[@]}" | tr ' ' '-')
decide "final students: blocks ${KEEP[*]}, KD weight $KDW, ep6"
run NN_Kt4_ep6 0 6 ple "$KDW" "$FTAG" "${FX[@]}"
run NN_Kt4_ep6 0 6 linear "$KDW" "$FTAG" "${FX[@]}"
run NN_Kt4_ep6 1 6 linear "$KDW" "$FTAG" "${FX[@]}"
finish "all phases"
