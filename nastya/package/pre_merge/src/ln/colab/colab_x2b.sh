#!/usr/bin/env bash
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/s10work}
RUN=${X2_RUN:-$DRIVE_DIR/run_x2b}
IMPORT=${X2_IMPORT:-$DRIVE_DIR/run_div/import}
ME=${X2B_CARD:-one}
case $ME in
  a)   DEF="hr d1 d0" ;;
  b)   DEF="xd" ;;
  *)   DEF="hr d1 d0 xd" ;;
esac
ARMS=${X2B_ARMS:-$DEF}
DEVICE=${LN_DEVICE:-cuda}
DRY=${X2_DRY:-0}
read -r -a EXTRA <<< "${LN_EXTRA:-}"
XB_EPOCHS=${XB_EPOCHS:-1}; D_EPOCHS=${D_EPOCHS:-1}
CTL1_MD5=f413e736d615f68134050bf7dd56ae16; CTL2_MD5=fbafa9026b504073bef1b31c9279782b
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/x2b_driver_$ME.log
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
RESTORE=$LOCAL/restore
if [ ! -s "$RESTORE/MANIFEST.json" ]; then
  [ -s "$RUN/import/restore.tar" ] || { say "STOP: no $RUN/import/restore.tar (ln/hist_restore.py output of the hub)"; exit 2; }
  mkdir -p "$RESTORE" && tar -xf "$RUN/import/restore.tar" -C "$RESTORE" || { say "STOP: restore.tar does not extract"; exit 2; }
fi
for t in $(seq 0 32 480) val test; do tag=$([ "$t" = val ] || [ "$t" = test ] && echo "$t" || echo "train_${t}_$((t + 32))")
  [ -s "$RESTORE/$tag.npz" ] || { say "STOP: no restore file for $tag"; exit 2; }; done
say "history restore: $("${PY:-python3}" -c "import json,sys; m=json.load(open(sys.argv[1])); r=sum(v['restored'] for v in m.values()); e=sum(v['events'] for v in m.values()); print(f'{r} events restored of {e} ({r / e:.4f})')" "$RESTORE/MANIFEST.json")"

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
  f=${X2B_T1:-$DRIVE_DIR/run_x2/import/t1_final.pt}
  [ -s "$f" ] || { say "STOP: no $f (the pilot's copy of t1)"; exit 2; }
  [ "$(md5sum "$f" | cut -d' ' -f1)" = "$CTL1_MD5" ] || { say "STOP: $f has another checksum than t1 of the hub"; exit 2; }
  say "t1 present, checksum matches the hub"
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
CTL1=${X2B_T1:-$DRIVE_DIR/run_x2/import/t1_final.pt}
if [ "$DRY" = 1 ]; then
  CTL1=$RUN/import/t1_final.pt
  [ -s "$CTL1" ] || { ln_py fit "${COMMON[@]}" --out "$LOCAL/dry_t1" --seed 951 --epochs 1 "${EXTRA[@]}" >> "$LOG" 2>&1 && cp "$LOCAL/dry_t1/final.pt" "$CTL1"; } \
    || { say "STOP: dry-run control t1 failed"; exit 2; }
fi
if [ ! -f "$RUN/smoke_ok_$ME" ]; then
  rm -rf "$LOCAL/x2b_smoke"
  ln_py fit "${COMMON[@]}" "${HOST[@]}" --out "$LOCAL/x2b_smoke" --x2 --x2-mult 1.5:4.0 --x2-super-pool 0.16 --hist-restore "$RESTORE" --tags train_0_32 \
        --init-from "$CTL1" --lr 2e-4 --x2-lr-mult 10 --warm 20 --max-steps "${X2_SMOKE_STEPS:-300}" --eval-every 1000000 --ckpt-every 1000000 --epochs 1 \
        "${EXTRA[@]}" > "$RUN/smoke_$ME.log" 2>&1 || { say "STOP: smoke failed: $(tail -2 "$RUN/smoke_$ME.log" | tr '\n' ' ')"; exit 4; }
  grep -q "FINAL" "$RUN/smoke_$ME.log" || { say "STOP: smoke did not finish, see $RUN/smoke_$ME.log"; exit 4; }
  say "smoke ok (dense X2 + restored history, one store): $(grep -h 'steps/s' "$RUN/smoke_$ME.log" | tail -1 | grep -o '[0-9.]* steps/s') |$(grep -h 'FINAL' "$RUN/smoke_$ME.log" | grep -o ' peak GPU memory.*') | $(grep -h 'X2 since' "$RUN/smoke_$ME.log" | tail -1 | cut -c1-160)"
  touch "$RUN/smoke_ok_$ME"
fi

pack() {
  local name=$1 tmp=$LOCAL/x2_$1.tar slot=$DRIVE_DIR/slot_x2b_$1.tar
  ( cd "$RUN" && tar -cf "$tmp" $(ls rows_*.npz "$name"/scores.json "$name"/log.txt "$name"/hold_*.np[yz] "$name"/val_*.npy "$name"/test*.npy 2> /dev/null) ) || return 0
  if [ -f "$slot" ]; then cat "$tmp" > "$slot"; say "$name -> slot slot_x2b_$name.tar ($(du -h "$tmp" | cut -f1))"; else say "$name: no slot $slot on Drive (results stay in $RUN/$name)"; fi
  [ -f "$DRIVE_DIR/slot_x2b_logs.tar" ] && ( cd "$RUN" && tar -cf - x2b_driver_*.log smoke_*.log parity_*.log tests_*.log train_*.log 2> /dev/null ) > "$DRIVE_DIR/slot_x2b_logs.tar"
  return 0
}
stop_file() { [ -f "$RUN/STOP" ] && { say "STOP file found - card $ME ends"; exit 0; }; }
fail() { say "$1: $2"; touch "$RUN/$1.FAILED"; return 1; }
control() {
  local name=$1 ckpt=$2 extra=${3:-} dir=$RUN/$1
  stop_file
  mkdir -p "$dir"; [ -s "$dir/final.pt" ] || cp "$ckpt" "$dir/final.pt"
  if [ ! -f "$dir/scores.json" ]; then
    say "$name: scoring"
    ln_py score "${COMMON[@]}" "${HOST[@]}" --out "$dir" --dump-hold $extra >> "$RUN/train_$name.log" 2>&1 || { fail "$name" "scoring FAILED: $(tail -2 "$RUN/train_$name.log" | tr '\n' ' ' | cut -c1-400)"; return 1; }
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
D0_EPOCHS=$("$PY" - "$STORE" "$ASSETS/rand_p.npz" "$D_EPOCHS" <<'PYEOF'
import sys, numpy as np
from pathlib import Path
st, rp, ep = Path(sys.argv[1]), np.load(sys.argv[2]), float(sys.argv[3])
fid, M = [], []
for t in range(0, 512, 32):
    with np.load(st / f"train_{t}_{t + 32}" / "feeds.npz") as f:
        fid.append(f["feed_id"].astype(np.int64)); M.append(np.diff(f["c_off"]))
fid, M = np.concatenate(fid), np.concatenate(M)
k = np.searchsorted(rp["feed_id"], fid).clip(0, len(rp["feed_id"]) - 1)
p = np.where(rp["feed_id"][k] == fid, np.nan_to_num(rp["p"][k]), 0.0)
n_pool = int(((p > 0.5) & (M >= 20)).sum()); n_all = len(fid)
print(f"{ep * n_pool / n_all:.5f}")
PYEOF
) || { say "STOP: cannot size d0"; exit 2; }
say "card $ME: arms $ARMS (d0 epochs $D0_EPOCHS = the pool's share of the train feeds)"
POOL="--only-pool --pool-p 0.5 --pool-min-m 20"
for m in $ARMS; do
  case $m in
    d1)  arm d1 "--seed 951 --init-from $CTL1 $POOL --epochs $D_EPOCHS $CONT --eval-every 500" "--dump-hold" ;;
    d0)  arm d0 "--seed 951 --init-from $CTL1 --epochs $D0_EPOCHS $CONT --eval-every 500" "--dump-hold" ;;
    hr)  control hr "$CTL1" "--hist-restore $RESTORE" ;;
    xd)  arm xd "--seed 951 --init-from $CTL1 --fit-days 11:13 --epochs $XB_EPOCHS $CONT $X2C --x2-mult 1.5:4.0 --x2-super-pool 0.16 --eval-every 1000" "--dump-x2-adj --dump-hold" ;;
    *)   say "unknown arm $m - skipped" ;;
  esac
done
say "card $ME: X2B ARMS DONE ($ARMS)"
