#!/usr/bin/env bash
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/s10work}
RUN=${X2_RUN:-$DRIVE_DIR/run_x2}
IMPORT=${X2_IMPORT:-$DRIVE_DIR/run_div/import}
ME=${X2_CARD:-one}
case $ME in
  a)   DEF="ctl1 xb0 xb xs1" ;;
  b)   DEF="ctl2 xf0 xf xs2" ;;
  *)   DEF="ctl1 xb0 xb xf0 xf xs1 ctl2 xs2" ;;
esac
ARMS=${X2_ARMS:-$DEF}
DEVICE=${LN_DEVICE:-cuda}
DRY=${X2_DRY:-0}
read -r -a EXTRA <<< "${LN_EXTRA:-}"
XB_EPOCHS=${XB_EPOCHS:-1}; XF_EPOCHS=${XF_EPOCHS:-2}; XS_EPOCHS=${XS_EPOCHS:-10}
CTL1_MD5=f413e736d615f68134050bf7dd56ae16; CTL2_MD5=fbafa9026b504073bef1b31c9279782b
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/x2_driver_$ME.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

if [ "$DEVICE" = cuda ]; then gpu=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1); else gpu="none (dry run), 99999, 0.0"; fi
mem=$(echo "$gpu" | awk -F', ' '{print $2}'); cc=$(echo "$gpu" | awk -F', ' '{print $3}')
ram=$(free -g 2> /dev/null | awk '/Mem/{print $2}')
say "GPU: $gpu; RAM ${ram:-?} GB; disk $(df -Pm "$LOCAL" | awk 'NR==2{print $4}') MB free; card $ME, arms: $ARMS"
HOST=()
if [ "${mem:-0}" -lt 39000 ]; then
  [ "${mem:-0}" -ge 20000 ] || { say "STOP: the card has ${mem} MiB; needs >= 20 GB (with --host-data) or >= 40 GB"; exit 2; }
  [ "${ram:-0}" -ge 40 ] || { say "STOP: --host-data keeps ~25 GB of train in host memory; this runtime has ${ram} GB RAM (choose «High RAM»)"; exit 2; }
  HOST=(--host-data); say "card < 40 GB: tables and stores stay in host memory (--host-data)"
fi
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
"$PY" -c "import polars, lightgbm, scipy" 2> /dev/null || { [ -z "${LN_PY:-}" ] && uv pip install -q --python "$PY" polars lightgbm scipy numpy==1.26.4; } \
  || { say "STOP: cannot install polars / lightgbm into $PY"; exit 2; }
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

ASSETS=$LOCAL/ln_assets; mkdir -p "$ASSETS"; [ -s "$ASSETS/rand_p.npz" ] || cp "$KIT/ln/assets/rand_p.npz" "$ASSETS/"
mkdir -p "$RUN/import"
if [ "$DRY" = 1 ]; then
  say "DRY RUN: store fingerprint, control checksums and GPU parity are skipped"
else
  if [ ! -f "$LOCAL/store_same" ]; then
    [ -s "$IMPORT/store_fp_h100.json" ] || { say "STOP: no $IMPORT/store_fp_h100.json"; exit 2; }
    "$PY" -I "$KIT/store_fp.py" "$STORE" "$LOCAL/store_fp_here.json" --check "$IMPORT/store_fp_h100.json" >> "$LOG" 2>&1 \
      || { say "STOP: the stores here differ from the H100 stores - the hold-out, the controls and the twin layer would not line up (see $LOG)"; exit 2; }
    touch "$LOCAL/store_same"
  fi
  say "stores equal the H100 stores array by array"
  [ -s "$ASSETS/stats_expo_16.pt" ] || { cp "$IMPORT/stats_expo_16.pt" "$ASSETS/" && say "statistics cache of the H100 copied"; } || say "no statistics cache - it is built here (~10 min)"
  for c in 1 2; do
    f=$RUN/import/t${c}_final.pt; want=$([ $c = 1 ] && echo $CTL1_MD5 || echo $CTL2_MD5)
    [ -s "$f" ] || { say "STOP: no $f (upload run_ln/t$c/final.pt of the hub)"; exit 2; }
    [ "$(md5sum "$f" | cut -d' ' -f1)" = "$want" ] || { say "STOP: $f has another checksum than t$c of the hub"; exit 2; }
  done
  say "controls t1 / t2 present, checksums match the hub"
fi

[ -d "$RUN/code/ln" ] || { mkdir -p "$RUN/code"; cp -r "$KIT/ln" "$RUN/code/"; }
( cd "$KIT" && find ln -name '*.py' | sort | xargs sha256sum ) > "$LOCAL/kit_code.sha"
( cd "$RUN/code" && find ln -name '*.py' | sort | xargs sha256sum ) > "$LOCAL/run_code.sha"
cmp -s "$LOCAL/kit_code.sha" "$LOCAL/run_code.sha" || say "NOTE: the code in $RUN/code differs from this kit - the pilot keeps the code it started with"
mkdir -p "$LOCAL/tmp"
export PYTHONPATH=$RUN/code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR=$LOCAL/tmp
COMMON=(--store "$STORE" --data "$DATA" --assets "$ASSETS" --device "$DEVICE")
ln_py() { "$PY" -m ln.train "$@"; }
if [ ! -f "$RUN/tests_ok_$ME" ]; then
  ( cd "$RUN/code" && "$PY" -m pytest -q -p no:cacheprovider --basetemp "$LOCAL/pytest_tmp" ln/tests ) > "$RUN/tests_$ME.log" 2>&1 || { say "STOP: tests failed: $(tail -3 "$RUN/tests_$ME.log" | tr '\n' ' ')"; exit 3; }
  say "tests: $(tail -1 "$RUN/tests_$ME.log")"; touch "$RUN/tests_ok_$ME"
fi
if [ "$DEVICE" = cuda ] && [ ! -f "$RUN/parity_ok_$ME" ]; then
  "$PY" -m ln.x2_check --parity --store "$STORE" --device cuda --feeds 2000 > "$RUN/parity_$ME.log" 2>&1 || { say "STOP: the X2 engine on the GPU differs from the CPU: $(tail -2 "$RUN/parity_$ME.log" | tr '\n' ' ')"; exit 4; }
  say "GPU parity: $(grep -h 'ms per' "$RUN/parity_$ME.log" | sed 's/.*\] //' | tr '\n' ';') $(tail -1 "$RUN/parity_$ME.log" | sed 's/.*\] //')"
  touch "$RUN/parity_ok_$ME"
fi
CTL1=$RUN/import/t1_final.pt; CTL2=$RUN/import/t2_final.pt
if [ "$DRY" = 1 ]; then
  for c in 1 2; do
    f=$RUN/import/t${c}_final.pt
    [ -s "$f" ] || { ln_py fit "${COMMON[@]}" --out "$LOCAL/dry_t$c" --seed $((950 + c)) --epochs 1 "${EXTRA[@]}" >> "$LOG" 2>&1 && cp "$LOCAL/dry_t$c/final.pt" "$f"; } \
      || { say "STOP: dry-run control t$c failed"; exit 2; }
  done
fi
if [ ! -f "$RUN/smoke_ok_$ME" ]; then
  rm -rf "$LOCAL/x2_smoke"
  ln_py fit "${COMMON[@]}" "${HOST[@]}" --out "$LOCAL/x2_smoke" --x2 --tags train_0_32 --init-from "$CTL1" --lr 2e-4 --x2-lr-mult 10 --warm 20 \
        --max-steps "${X2_SMOKE_STEPS:-300}" --eval-every 1000000 --ckpt-every 1000000 --epochs 1 "${EXTRA[@]}" > "$RUN/smoke_$ME.log" 2>&1 \
    || { say "STOP: smoke failed: $(tail -2 "$RUN/smoke_$ME.log" | tr '\n' ' ')"; exit 4; }
  grep -q "FINAL" "$RUN/smoke_$ME.log" || { say "STOP: smoke did not finish, see $RUN/smoke_$ME.log"; exit 4; }
  say "smoke ok (X2, one store): $(grep -h 'steps/s' "$RUN/smoke_$ME.log" | tail -1 | grep -o '[0-9.]* steps/s') |$(grep -h 'FINAL' "$RUN/smoke_$ME.log" | grep -o ' peak GPU memory.*') | $(grep -h 'X2 since' "$RUN/smoke_$ME.log" | tail -1 | cut -c1-160)"
  touch "$RUN/smoke_ok_$ME"
fi

pack() {
  local name=$1 tmp=$LOCAL/x2_$1.tar slot=$DRIVE_DIR/slot_x2_$1.tar
  ( cd "$RUN" && tar -cf "$tmp" $(ls rows_*.npz "$name"/scores.json "$name"/log.txt "$name"/hold_*.np[yz] "$name"/val_*.npy "$name"/test*.npy 2> /dev/null) ) || return 0
  if [ -f "$slot" ]; then cat "$tmp" > "$slot"; say "$name -> slot slot_x2_$name.tar ($(du -h "$tmp" | cut -f1))"; else say "$name: no slot $slot on Drive (results stay in $RUN/$name)"; fi
  [ -f "$DRIVE_DIR/slot_x2_logs.tar" ] && ( cd "$RUN" && tar -cf - x2_driver_*.log smoke_*.log parity_*.log tests_*.log train_*.log 2> /dev/null ) > "$DRIVE_DIR/slot_x2_logs.tar"
  return 0
}
stop_file() { [ -f "$RUN/STOP" ] && { say "STOP file found - card $ME ends"; exit 0; }; }
fail() { say "$1: $2"; touch "$RUN/$1.FAILED"; return 1; }
control() {
  local name=$1 ckpt=$2 dir=$RUN/$1
  stop_file
  mkdir -p "$dir"; [ -s "$dir/final.pt" ] || cp "$ckpt" "$dir/final.pt"
  if [ ! -f "$dir/scores.json" ]; then
    say "$name: scoring"
    ln_py score "${COMMON[@]}" "${HOST[@]}" --out "$dir" --dump-hold >> "$RUN/train_$name.log" 2>&1 || { fail "$name" "scoring FAILED: $(tail -2 "$RUN/train_$name.log" | tr '\n' ' ' | cut -c1-400)"; return 1; }
  fi
  say "$name: $(tr -d '\n' < "$dir/scores.json")"; pack "$name"
}
arm() {
  local name=$1 fitf=$2 scoref=$3 dir=$RUN/$1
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
  pack "$name"
}
CONT="--lr 2e-4 --warm 200"
X2C="--x2 --x2-lr-mult 10"
say "card $ME: arms $ARMS"
for m in $ARMS; do
  case $m in
    ctl1) control ctl1 "$CTL1" ;;
    ctl2) control ctl2 "$CTL2" ;;
    xb0)  arm xb0 "--seed 951 --init-from $CTL1 --fit-days 11:13 --epochs $XB_EPOCHS $CONT --eval-every 1000" "--dump-hold" ;;
    xb)   arm xb  "--seed 951 --init-from $CTL1 --fit-days 11:13 --epochs $XB_EPOCHS $CONT $X2C --eval-every 1000" "--dump-x2-adj --dump-hold" ;;
    xf0)  arm xf0 "--seed 951 --init-from $CTL1 --epochs $XF_EPOCHS $CONT --eval-every 5000" "--dump-hold" ;;
    xf)   arm xf  "--seed 951 --init-from $CTL1 --epochs $XF_EPOCHS $CONT $X2C --eval-every 5000" "--dump-x2-adj --dump-hold" ;;
    xs1)  arm xs1 "--seed 951 --epochs $XS_EPOCHS --x2 --eval-every 5000" "--dump-x2-adj --dump-hold" ;;
    xs2)  arm xs2 "--seed 952 --epochs $XS_EPOCHS --x2 --eval-every 5000" "--dump-x2-adj --dump-hold" ;;
    *)    say "unknown arm $m - skipped" ;;
  esac
done
say "card $ME: X2 PILOT DONE ($ARMS)"
