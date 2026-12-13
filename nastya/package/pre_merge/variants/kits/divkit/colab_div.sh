#!/usr/bin/env bash
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/s10work}
RUN=${DIV_RUN:-$DRIVE_DIR/run_div}
MEMBERS=${LN_MEMBERS:-"h1 ncl1 aug1 bst1 nh1 rec1 long1 lam1 wb1 n1 chr1 sw1"}
SLOT=${DIV_SLOT:-slot_div_results.tar}
ME=${LN_CARD:-a}
DEVICE=${LN_DEVICE:-cuda}
read -r -a EXTRA <<< "${LN_EXTRA:-}"
WAIT_MAX=${DIV_WAIT_MAX:-43200}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/div_driver_$ME.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

if [ "$DEVICE" = cuda ]; then gpu=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1); else gpu="none (dry run), 99999, 0.0"; fi
mem=$(echo "$gpu" | awk -F', ' '{print $2}'); cc=$(echo "$gpu" | awk -F', ' '{print $3}')
say "GPU: $gpu; RAM $(free -g 2> /dev/null | awk '/Mem/{print $2}') GB; disk $(df -Pm "$LOCAL" | awk 'NR==2{print $4}') MB free; card $ME, members: $MEMBERS"
HOST=()
ram=$(free -g 2> /dev/null | awk '/Mem/{print $2}')
if [ "${mem:-0}" -lt 39000 ]; then
  [ "${mem:-0}" -ge 20000 ] || { say "STOP: the card has ${mem} MiB; needs >= 20 GB (with --host-data) or >= 40 GB"; exit 2; }
  [ "${ram:-0}" -ge 40 ] || { say "STOP: --host-data keeps ~25 GB of train in host memory; this runtime has ${ram} GB RAM (choose «High RAM»)"; exit 2; }
  HOST=(--host-data); say "card < 40 GB: tables and stores stay in host memory (--host-data)"
fi
[ -n "${LN_HOST_DATA:-}" ] && [ ${#HOST[@]} -eq 0 ] && { HOST=(--host-data); say "LN_HOST_DATA set: --host-data forced"; }
PY=${LN_PY:-$LOCAL/venv/bin/python}
if [ "${cc%%.*}" -ge 10 ]; then torch_pin=2.7.1; index=https://download.pytorch.org/whl/cu128
else torch_pin=2.6.0; index=https://download.pytorch.org/whl/cu124; fi
cuda_ok() { [ "$DEVICE" != cuda ] || "$PY" -c "import torch; x = torch.ones(64, 64, device='cuda'); assert float((x @ x).sum()) == 64 ** 3" > /dev/null 2>&1; }
if [ -z "${LN_PY:-}" ] && [ ! -x "$PY" ]; then pip -q install uv; uv venv -q --python 3.12 "$LOCAL/venv"; fi
if [ -n "${LN_PY:-}" ]; then cuda_ok || { say "STOP: $PY cannot run a CUDA kernel on this card ($gpu)"; exit 2; }
elif ! cuda_ok; then
  say "venv: installing torch $torch_pin ($index) for compute capability $cc"
  command -v uv > /dev/null || pip -q install uv
  uv pip install -q --python "$PY" "torch==$torch_pin" --index-url "$index"
  uv pip install -q --python "$PY" numpy==1.26.4 pytest
  cuda_ok || { say "STOP: torch in $LOCAL/venv cannot run a CUDA kernel on this card ($gpu)"; exit 2; }
fi
"$PY" -c "import pytest" 2> /dev/null || { [ -z "${LN_PY:-}" ] && uv pip install -q --python "$PY" pytest; } || { say "STOP: no pytest in $PY"; exit 2; }
"$PY" -c "import torch, numpy; print('torch', torch.__version__, torch.cuda.get_device_name() if '$DEVICE' == 'cuda' else 'cpu', 'numpy', numpy.__version__)" | tee -a "$LOG"

DATA=${LN_DATA:-$LOCAL/competition}
emb_ok() { for s in train val test; do [ -s "$DATA/$s/item_embeddings/data.memmap" ] && [ -s "$DATA/$s/item_embeddings/data.meta" ] || return 1; done; }
if ! emb_ok; then
  if [ -f "$DRIVE_DIR/competition.tar" ]; then say "raw data: extracting the item tables from competition.tar"; tar -xf "$DRIVE_DIR/competition.tar" -C "$LOCAL" --wildcards '*item_embeddings*'
  elif [ -d "$DRIVE_DIR/competition" ]; then
    say "raw data: copying the item tables"
    for s in train val test; do mkdir -p "$DATA/$s"; cp -r "$DRIVE_DIR/competition/$s/item_embeddings" "$DATA/$s/"; done
  else say "STOP: no $DRIVE_DIR/competition(.tar)"; exit 2; fi
  emb_ok || { say "STOP: item tables are incomplete in $DATA"; exit 2; }
fi
STORE=${LN_STORE:-$LOCAL/store}
store_ok() { for t in $(seq 0 32 480); do d=$STORE/train_${t}_$((t + 32)); [ -s "$d/feeds.npz" ] && [ -s "$d/cand.npz" ] && [ -s "$d/hist.npz" ] || return 1; done
             for s in val test; do [ -s "$STORE/$s/feeds.npz" ] && [ -s "$STORE/$s/cand.npz" ] && [ -s "$STORE/$s/hist.npz" ] || return 1; done; }
if ! store_ok; then
  [ -f "$DRIVE_DIR/s10_store.tar" ] || { say "STOP: no $DRIVE_DIR/s10_store.tar"; exit 2; }
  say "stores: extracting feeds / cand / hist from s10_store.tar"
  tar -xf "$DRIVE_DIR/s10_store.tar" -C "$LOCAL" --wildcards '*/feeds.npz' '*/cand.npz' '*/hist.npz'
  store_ok || { say "STOP: stores are incomplete in $STORE"; exit 2; }
fi
say "data ok: item tables $(du -sh "$DATA" | cut -f1), stores $(du -sh "$STORE" | cut -f1)"

if [ ! -f "$LOCAL/store_same_$ME" ] && [ ! -f "$LOCAL/store_diff_$ME" ]; then
  if [ -s "$RUN/import/store_fp_h100.json" ] && "$PY" -I "$KIT/store_fp.py" "$STORE" "$LOCAL/store_fp_here.json" --check "$RUN/import/store_fp_h100.json" >> "$LOG" 2>&1; then
    touch "$LOCAL/store_same_$ME"
  else
    touch "$LOCAL/store_diff_$ME"
  fi
fi
ASSETS=$LOCAL/ln_assets; mkdir -p "$ASSETS"; [ -s "$ASSETS/rand_p.npz" ] || cp "$KIT/ln/assets/rand_p.npz" "$ASSETS/"
if [ -f "$LOCAL/store_same_$ME" ]; then
  SAME=1
  say "stores equal the H100 stores array by array: h0 and t1-t3 of the H100 are used"
  [ -s "$ASSETS/stats_expo_16.pt" ] || { [ -s "$RUN/import/stats_expo_16.pt" ] && cp "$RUN/import/stats_expo_16.pt" "$ASSETS/" && say "statistics cache of the H100 copied"; }
else
  SAME=0
  say "WARNING: the stores here differ from the H100 stores (or no fingerprint): h0 is trained here again, the wide teacher uses the members of this queue only"
  if [ -f "$RUN/h0/FROM_H100" ]; then mv "$RUN/h0" "$RUN/h0_h100_other_rows_$(date +%s)"; fi
  case " $MEMBERS " in *" h1 "*) MEMBERS="h0 $MEMBERS" ;; esac
fi

[ -d "$RUN/code/ln" ] || { mkdir -p "$RUN/code"; cp -r "$KIT/ln" "$RUN/code/"; }
( cd "$KIT" && find ln -name '*.py' | sort | xargs sha256sum ) > "$LOCAL/kit_code.sha"
( cd "$RUN/code" && find ln -name '*.py' | sort | xargs sha256sum ) > "$LOCAL/run_code.sha"
cmp -s "$LOCAL/kit_code.sha" "$LOCAL/run_code.sha" || say "NOTE: the code in $RUN/code differs from this kit - the queue keeps the code it started with"
mkdir -p "$LOCAL/tmp"
export PYTHONPATH=$RUN/code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR=$LOCAL/tmp
COMMON=(--store "$STORE" --data "$DATA" --assets "$ASSETS" --device "$DEVICE")
ln_py() { "$PY" -m ln.train "$@"; }
if [ ! -f "$RUN/tests_ok_$ME" ]; then
  ( cd "$RUN/code" && "$PY" -m pytest -q -p no:cacheprovider --basetemp "$LOCAL/pytest_tmp" ln/tests ) > "$RUN/tests_$ME.log" 2>&1 || { say "STOP: tests failed: $(tail -3 "$RUN/tests_$ME.log" | tr '\n' ' ')"; exit 3; }
  say "tests: $(tail -1 "$RUN/tests_$ME.log")"; touch "$RUN/tests_ok_$ME"
fi
if [ ! -f "$RUN/smoke_ok_$ME" ]; then
  rm -rf "$LOCAL/ln_smoke"
  ln_py fit "${COMMON[@]}" "${HOST[@]}" --out "$LOCAL/ln_smoke" --tags train_0_32 --max-steps "${LN_SMOKE_STEPS:-400}" --eval-every 1000000 --ckpt-every 1000000 --epochs 1 \
        --age-aug --cand-drop 0.3 --hist-cut 0.3 "${EXTRA[@]}" > "$RUN/smoke_$ME.log" 2>&1 || { say "STOP: smoke failed: $(tail -2 "$RUN/smoke_$ME.log" | tr '\n' ' ')"; exit 4; }
  grep -q "FINAL" "$RUN/smoke_$ME.log" || { say "STOP: smoke did not finish, see $RUN/smoke_$ME.log"; exit 4; }
  say "smoke ok: $(grep -h 'steps/s' "$RUN/smoke_$ME.log" | tail -1 | grep -o '[0-9.]* steps/s') (one store) |$(grep -h 'FINAL' "$RUN/smoke_$ME.log" | grep -o ' peak GPU memory.*')"
  touch "$RUN/smoke_ok_$ME"
fi

pack() {
  local tmp=$LOCAL/results_div_$ME.tar
  ( cd "$RUN" && tar -cf "$tmp" $(ls rows_*.npz */scores.json */val_*.npy */test.npy */log.txt div_driver_*.log w_boost.log 2> /dev/null) ) || return 0
  if [ -f "$DRIVE_DIR/$SLOT" ]; then cat "$tmp" > "$DRIVE_DIR/$SLOT"; say "results -> slot $SLOT ($(du -h "$tmp" | cut -f1))"; fi
}
stop_file() { [ -f "$RUN/STOP" ] && { say "STOP file found - card $ME ends"; pack; exit 0; }; }
fail() { say "$1: $2"; touch "$RUN/$1.FAILED"; return 1; }
member() {
  local name=$1 fitf=$2 scoref=${3:-} dir=$RUN/$1
  stop_file
  [ -f "$RUN/$name.FAILED" ] && { say "$name: marked FAILED earlier - skipped (delete $RUN/$name.FAILED to retry)"; return 1; }
  if [ ! -f "$dir/DONE" ]; then
    say "$name: training start / resume: $fitf"
    ln_py fit "${COMMON[@]}" "${HOST[@]}" --out "$dir" $fitf "${EXTRA[@]}" >> "$RUN/train_$name.log" 2>&1 || { fail "$name" "training FAILED: $(tail -2 "$RUN/train_$name.log" | tr '\n' ' ' | cut -c1-400)"; return 1; }
    [ -f "$dir/DONE" ] || { fail "$name" "ended without the DONE marker"; return 1; }
  fi
  if [ ! -f "$dir/scores.json" ]; then
    ln_py score "${COMMON[@]}" "${HOST[@]}" --out "$dir" $scoref >> "$RUN/train_$name.log" 2>&1 || { fail "$name" "scoring FAILED: $(tail -2 "$RUN/train_$name.log" | tr '\n' ' ' | cut -c1-400)"; return 1; }
  fi
  say "$name: $(tr -d '\n' < "$dir/scores.json") | $(grep -h 'steps/s' "$dir/log.txt" | tail -1 | grep -o '[0-9.]* steps/s') | GUARD: $(grep -ch GUARD "$dir/log.txt")"
  pack
}
REF=$RUN/ref_oof.npy
ref_build() {
  [ -s "$RUN/h0/train_scores.npy" ] && [ -s "$RUN/h1/train_scores.npy" ] || return 1
  if [ ! -s "$REF" ]; then
    ln_py teacher --members "$RUN/h0,$RUN/h1" --oof 2:in --store "$STORE" ${DIV_TAGS:+--tags $DIV_TAGS} --out "$LOCAL/ref_oof_$ME.npy" >> "$LOG" 2>&1 \
      && cp "$LOCAL/ref_oof_$ME.npy" "$RUN/ref_oof.$ME.tmp.npy" && mv "$RUN/ref_oof.$ME.tmp.npy" "$REF" && say "out-of-fold reference written" || { say "out-of-fold reference FAILED"; return 1; }
  fi
  if [ ! -s "$RUN/w_boost.npz" ]; then
    "$PY" -m ln.mkweights boost --store "$STORE" ${DIV_TAGS:+--tags $DIV_TAGS} --ref "$REF" --out "$LOCAL/w_boost_$ME.npz" > "$RUN/w_boost.log" 2>&1 \
      && cp "$LOCAL/w_boost_$ME.npz" "$RUN/w_boost.$ME.tmp.npz" && mv "$RUN/w_boost.$ME.tmp.npz" "$RUN/w_boost.npz" && say "$(tail -1 "$RUN/w_boost.log")" || say "boost weights FAILED"
  fi
  return 0
}
need_ref() {
  local name=$1
  until [ -s "$REF" ]; do
    ref_build && [ -s "$REF" ] && break
    for h in h0 h1; do [ -f "$RUN/$h.FAILED" ] && { say "$name: skipped - $h failed, no reference"; return 1; }; done
    stop_file; say "$name: waiting for the out-of-fold reference (h0 + h1)"; sleep 600
  done
}
T_LIST="aug1 lam1 wb1 n1 chr1 ncl1"
wide_teacher() {
  local T2=$RUN/teacher_wide.npy TM=() m t0=$(date +%s) left
  while [ ! -s "$T2" ]; do
    TM=(); left=""
    [ "$SAME" = 1 ] && for m in t1 t2 t3; do [ -s "$RUN/import/$m/train_scores.npy" ] && TM+=("$RUN/import/$m"); done
    for m in $T_LIST; do
      if [ -s "$RUN/$m/train_scores.npy" ] && [ -f "$RUN/$m/scores.json" ]; then TM+=("$RUN/$m")
      elif [ ! -f "$RUN/$m.FAILED" ]; then left="$left $m"; fi
    done
    if [ -z "$left" ] || [ $(( $(date +%s) - t0 )) -ge "$WAIT_MAX" ]; then
      [ "${#TM[@]}" -ge 6 ] || { say "sw1: wide teacher skipped - only ${#TM[@]} members with train scores"; return 1; }
      ln_py teacher --members "$(IFS=,; echo "${TM[*]}")" --out "$LOCAL/teacher_wide_$ME.npy" >> "$LOG" 2>&1 \
        && cp "$LOCAL/teacher_wide_$ME.npy" "$RUN/teacher_wide.$ME.tmp.npy" && mv "$RUN/teacher_wide.$ME.tmp.npy" "$T2" \
        && say "wide teacher: mean of ${#TM[@]} members: ${TM[*]##*/}" || { say "wide teacher FAILED"; return 1; }
    else
      stop_file; say "sw1: waiting for the teacher members:$left"; sleep 900
    fi
  done
}

say "card $ME: queue $MEMBERS"
for m in $MEMBERS; do
  case $m in
    h0)    member h0 "--seed 970 --user-fold 2:0:in --epochs 10" "--dump-train" ;;
    h1)    member h1 "--seed 971 --user-fold 2:1:in --epochs 10" "--dump-train" && ref_build ;;
    ncl1)  need_ref ncl1 && member ncl1 "--seed 976 --epochs 10 --ncl 10 --ncl-floor 0.80 --ref $REF" "--dump-train" ;;
    aug1)  member aug1 "--seed 979 --epochs 10 --age-aug --cand-drop 0.3 --hist-cut 0.3" "--dump-train" ;;
    bst1)  need_ref bst1 && member bst1 "--seed 977 --epochs 10 --boost 1.0 --boost-own 0.5 --ref $REF" ;;
    nh1)   member nh1 "--seed 983 --epochs 6 --no-hist" ;;
    rec1)  member rec1 "--seed 981 --epochs 10 --fit-days 8:14" ;;
    long1) member long1 "--seed 982 --epochs 10 --fit-m 100:100000 --lam-w 0.5" ;;
    lam1)  member lam1 "--seed 980 --epochs 10 --lam-w 0.5" "--dump-train" ;;
    wb1)   need_ref wb1 && { [ -s "$RUN/w_boost.npz" ] || ref_build; [ -s "$RUN/w_boost.npz" ] && member wb1 "--seed 978 --epochs 10 --feed-w $RUN/w_boost.npz" "--dump-train"; } ;;
    n1)    member n1 "--seed 955 --epochs 10 --no-expo" "--dump-train" ;;
    chr1)  member chr1 "--seed 984 --epochs 10 --chrono --cool-recent 4" "--dump-train" ;;
    sw1)   wide_teacher && member sw1 "--seed 964 --epochs 10 --teacher $RUN/teacher_wide.npy --kd 0.5" ;;
    *)     say "unknown member $m - skipped" ;;
  esac
done
pack
say "card $ME: DIV QUEUE DONE ($MEMBERS)"
