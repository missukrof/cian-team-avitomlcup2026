#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C="${GPU_ALL_CONFIG:-configs/v1_full_all.yaml}"; A="${GPU_ALL_A:-artifacts_v1_full_all}"; OUT="${GPU_ALL_OUT:-artifacts_nn_full_all}"
N40="${GPU_ALL_N40:-artifacts_nn_full_neg40}"
read -r -a TRAIN_EXTRA <<< "${GPU_ALL_TRAIN_ARGS:-}"
absp() { case "$1" in /*) echo "$1" ;; *) echo "$(pwd)/$1" ;; esac; }
HL="${GPU_ALL_HIST:-256}"
HS=$([ "$HL" = 64 ] && echo "" || echo "_l$HL")
RUNS="${GPU_ALL_RUNS:-ple0 lin0 lin1}"
WORKERS="${GPU_ALL_WORKERS:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}"
MEMBERS=(NN_BNEG40_ep4_b_hist_ple_tower_pd0.3_aux0.5_s0 NN_BNEG40_ep4_b_hist_ple_tower_pd0.3_aux0.5_wa_s1 NN_BNEG40_ep4_b_hist_ple_tower_pd0.3_aux0.5_wa_s2
         NN_BNEG40_ep6_b_hist_ple_tower_pd0.3_aux0.5_wa_s0 NN_BNEG40_ep4_b_hist_tower_pd0.3_aux0.5_wa_s0 NN_BNEG40_ep4_b_hist_tower_pd0.3_aux0.5_wa_s1)
CONTROL=$N40/NN_BNEG40t4_ep4_b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel_s0_val.parquet

for f in feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$N40/$f.npz" || { echo "missing or broken $N40/$f.npz: the neg40 stores are reused"; exit 1; }
done
[ -f "$N40/quantile_edges.npz" ] || { echo "no $N40/quantile_edges.npz"; exit 1; }
MODEL_ARGS=()
for m in "${MEMBERS[@]}"; do
  [ -f "$N40/$m.pt" ] || { echo "teacher member $N40/$m.pt missing"; exit 1; }
  MODEL_ARGS+=(--model "$N40/$m.pt")
done
$AR --config $C nn-feeds --help | grep -q -- "--x-dtype" || { echo "nn-feeds has no --x-dtype: unpack the stage-L code first"; exit 1; }
$AR --config $C nn-train --help | grep -q -- "--length-buckets" || { echo "nn-train has no --length-buckets: unpack the stage-L code first"; exit 1; }
$AR --config $C nn-teacher --help | grep -q -- "--length-sort" || { echo "nn-teacher has no --length-sort: unpack the stage-L code first"; exit 1; }
[ -f "$CONTROL" ] || echo "[$(ts)] note: no control $CONTROL - the harm check after L2 is skipped"
mkdir -p "$A" "$OUT"
echo "[$(ts)] stage L: every candidate, history $HL, runs: $RUNS | $(df -h . | tail -1 | awk '{print "free disk " $4}') | $(free -g 2>/dev/null | awk '/^Mem:/ {print "RAM available " $7 " GB"}')"

rm -f "$OUT"/*.tmp.npz
if npz_ok "$OUT/feeds_train.npz"; then
  echo "[$(ts)] feeds_train (every candidate): exists, kept"
else
  if [ ! -d "$A/features_train_sample.parts" ] || [ ! -f "$A/features_train_sample.parts/.done" ]; then
    rm -rf "$A/features_train_sample.parts"
    need_free_gb "${GPU_ALL_MIN_FREE_GB:-47}" || exit 1
    step l_feat_train $AR --config $C build-features --split train --workers "$WORKERS" || exit 1
    touch "$A/features_train_sample.parts/.done"
  fi
  need_free_gb 2 || exit 1
  step l_feeds_train $AR --config $C nn-feeds --split train --from-artifacts $A --x-dtype uint8 --edges-from $N40/quantile_edges.npz \
    --drop-features || exit 1
fi
if npz_ok "$OUT/feeds_train.npz" && [ -d "$A/features_train_sample.parts" ]; then
  rm -rf "$A/features_train_sample.parts"
  df -h . | tail -1 | awk -v t="$(ts)" '{print "[" t "] train features dropped: free disk " $4}'
fi
.venv/bin/python -I -c "
import os, sys, numpy as np
a = np.load('$OUT/feeds_train.npz')['feed_id']
refs = [np.load(f)['feed_id'] for f in ('$N40/hist_train.npz', '$N40/feeds_train.npz') if os.path.exists(f)]
sys.exit(0 if all(np.array_equal(a, b) for b in refs) else 1)" || { echo "feeds_train of $OUT and the neg40 stores hold different feeds: stop"; exit 1; }
for f in feeds_val feeds_test hist_train hist_val hist_test; do
  ln -sf "$(absp "$N40")/$f.npz" "$OUT/$f.npz"
  [ -f "$N40/$f.json" ] && ln -sf "$(absp "$N40")/$f.json" "$OUT/$f.json"
done
cmp -s "$OUT/quantile_edges.npz" "$N40/quantile_edges.npz" || .venv/bin/python -I -c "
import sys, numpy as np
a, b = np.load('$OUT/quantile_edges.npz'), np.load('$N40/quantile_edges.npz')
sys.exit(0 if sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files) else 1)" || {
  echo "quantile edges of $OUT differ from $N40: the store was not encoded with --edges-from - rebuild it"; exit 1; }
echo "[$(ts)] stage L train store ready: $(du -shL $OUT/feeds_train.npz | cut -f1)"
[ "${GPU_ALL_STOP_AFTER:-}" = data ] && { echo "[$(ts)] stopped after the store (GPU_ALL_STOP_AFTER)"; exit 0; }

if [ -f "$OUT/teacher_n22rel_train.npy" ] && [ -f "$OUT/teacher_n22rel_train.json" ]; then
  echo "[$(ts)] teacher n22rel (every candidate): exists, kept"
else
  need_free_gb 10 || exit 1
  step l_teacher_train $AR --config $C nn-teacher --name n22rel --target relevance --split train --length-sort "${MODEL_ARGS[@]}" || exit 1
  rm -rf "$OUT/teacher_cache"
fi

if [ -n "$HS" ]; then
  for s in train val test; do
    if npz_ok "$OUT/hist_$s$HS.npz"; then continue; fi
    if npz_ok "$N40/hist_$s$HS.npz"; then
      ln -sf "$(absp "$N40")/hist_$s$HS.npz" "$OUT/hist_$s$HS.npz"; [ -f "$N40/hist_$s$HS.json" ] && ln -sf "$(absp "$N40")/hist_$s$HS.json" "$OUT/hist_$s$HS.json"
      echo "[$(ts)] hist_$s$HS: linked from $N40"; continue
    fi
    need_free_gb "$([ $s = train ] && echo 17 || echo 2)" || exit 1
    step "l_hist_${s}_l$HL" $AR --config $C nn-hist --split $s --from-artifacts $A --max-len "$HL" || exit 1
  done
fi
echo "[$(ts)] stage L data ready: $(du -shL $OUT/feeds_train.npz | cut -f1) train store, history $HL | $(df -h . | tail -1 | awk '{print "free disk " $4}')"
[ "${GPU_ALL_STOP_AFTER:-}" = teacher ] && { echo "[$(ts)] stopped after the teacher (GPU_ALL_STOP_AFTER)"; exit 0; }

POS=(--history --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995 --teacher n22rel --kd-weight 0.5 --length-buckets)
[ -n "$HS" ] && POS+=(--hist-suffix "$HS")
PT=tower_pd0.3_aux0.5_kd0.5_n22rel_lb_wa
stems=()
gate() { local name=$1; shift; $AR --config $C nn-gate --name "$name" "$@" --min-gain 0.0005 | tee -a logs/l_decisions.txt; return "${PIPESTATUS[0]}"; }
for r in $RUNS; do
  case $r in
    ple0) seed=0; num=(--num-emb ple); tag=_ple ;;
    lin0) seed=0; num=(); tag="" ;;
    lin1) seed=1; num=(); tag="" ;;
    *) echo "unknown run $r"; continue ;;
  esac
  stem="NN_ALLt4_ep4_b_hist${HS}${tag}_${PT}_s${seed}"
  if [ -f "$OUT/${stem}_val.parquet" ]; then echo "[$(ts)] $stem: exists, kept"; stems+=("$stem"); continue; fi
  need_free_gb 3 || exit 1
  step "l_student_$r" $AR --config $C nn-train --label NN_ALLt4_ep4 --seed $seed --epochs 4 "${num[@]}" "${POS[@]}" "${TRAIN_EXTRA[@]}" && stems+=("$stem")
  if [ "$r" = ple0 ] && [ -f "$CONTROL" ] && [ -f "$OUT/${stem}_val.parquet" ]; then
    gate L2_gain --treat "$stem" --control "$CONTROL"
    if gate L2_harm --treat "$CONTROL" --control "$stem" && [ -z "${GPU_ALL_FORCE:-}" ]; then
      echo "[$(ts)] all-data KD S1-ple is worse than its neg40 control by >= 0.0005: the linear students are not trained" | tee -a logs/l_decisions.txt
      break
    fi
    [ "${GPU_ALL_STOP_AFTER:-}" = ple ] && { echo "[$(ts)] stopped after KD S1-ple (GPU_ALL_STOP_AFTER)"; break; }
  fi
done
[ ${#stems[@]} -gt 0 ] && scripts/pack_results.sh l4_all "${stems[@]}"
[ -f logs/l_decisions.txt ] && zip -qj results_l4_all.zip logs/l_decisions.txt 2>/dev/null
echo "[$(ts)] stage L (all data) done: ${stems[*]}"
