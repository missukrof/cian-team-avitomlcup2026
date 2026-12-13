#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/s10work}
RUN=${LN_RUN:-$DRIVE_DIR/run_ln}
MEMBERS=${LN_MEMBERS:-"t1 t2 t3 s1 s2"}
TEACH=${LN_TEACH:-"t1 t2 t3"}
SLOT=${LN_SLOT:-slot_ln_results.tar}
CAL_MIN=${LN_CAL_MIN:-0.3800}
CAL_HOLD_MIN=${LN_CAL_HOLD_MIN:-0.2968}
CAL=${LN_CAL_NAME:-cal3}
T_MIN=${LN_T_MIN:-0.3900}
ME=${LN_CARD:-a}
DEVICE=${LN_DEVICE:-cuda}
EPOCHS=${LN_EPOCHS:-10}; CAL_EPOCHS=${LN_CAL_EPOCHS:-3}; CAL_TAGS=${LN_CAL_TAGS:-train_0_32,train_256_288}
read -r -a EXTRA <<< "${LN_EXTRA:-}"
read -r -a FT_EXTRA <<< "${LN_FT_EXTRA:-}"
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/ln_driver_$ME.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

if [ "$DEVICE" = cuda ]; then gpu=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1); else gpu="none (dry run), 99999, 0.0"; fi
mem=$(echo "$gpu" | awk -F', ' '{print $2}'); cc=$(echo "$gpu" | awk -F', ' '{print $3}')
say "GPU: $gpu; RAM $(free -g 2> /dev/null | awk '/Mem/{print $2}') GB; disk $(df -Pm "$LOCAL" | awk 'NR==2{print $4}') MB free; members: $MEMBERS"
[ "${mem:-0}" -ge 39000 ] || { say "STOP: the family keeps all of train on the card and needs >= 40 GB; this card has ${mem} MiB"; exit 2; }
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

[ -d "$RUN/code/ln" ] || { mkdir -p "$RUN/code"; cp -r "$KIT/ln" "$RUN/code/"; }
( cd "$KIT" && find ln -name '*.py' | sort | xargs sha256sum ) > "$LOCAL/kit_code.sha"
( cd "$RUN/code" && find ln -name '*.py' | sort | xargs sha256sum ) > "$LOCAL/run_code.sha"
cmp -s "$LOCAL/kit_code.sha" "$LOCAL/run_code.sha" || say "NOTE: the code in $RUN/code differs from this kit - the chain keeps the code it started with"
ASSETS=$LOCAL/ln_assets; mkdir -p "$ASSETS"; [ -s "$ASSETS/rand_p.npz" ] || cp "$KIT/ln/assets/rand_p.npz" "$ASSETS/"
mkdir -p "$LOCAL/tmp"
export PYTHONPATH=$RUN/code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR=$LOCAL/tmp
COMMON=(--store "$STORE" --data "$DATA" --assets "$ASSETS" --device "$DEVICE")
ln_py() { "$PY" -m ln.train "$@"; }

if [ ! -f "$RUN/tests_ok_$ME" ]; then
  ( cd "$RUN/code" && "$PY" -m pytest -q -p no:cacheprovider --basetemp "$LOCAL/pytest_tmp" ln/tests ) > "$RUN/tests_$ME.log" 2>&1 || { say "STOP: tests failed, see $RUN/tests_$ME.log: $(tail -3 "$RUN/tests_$ME.log" | tr '\n' ' ')"; exit 3; }
  say "tests: $(tail -1 "$RUN/tests_$ME.log")"; touch "$RUN/tests_ok_$ME"
fi

if [ ! -f "$RUN/smoke_ok_$ME" ]; then
  rm -rf "$LOCAL/ln_smoke"
  ln_py fit "${COMMON[@]}" --out "$LOCAL/ln_smoke" --tags train_0_32 --max-steps "${LN_SMOKE_STEPS:-400}" --eval-every 1000000 --ckpt-every 1000000 --epochs 1 "${EXTRA[@]}" > "$RUN/smoke_$ME.log" 2>&1 \
    || { say "STOP: smoke failed, see $RUN/smoke_$ME.log: $(tail -2 "$RUN/smoke_$ME.log" | tr '\n' ' ')"; exit 4; }
  grep -q "FINAL" "$RUN/smoke_$ME.log" && grep -q "EVAL step" "$RUN/smoke_$ME.log" || { say "STOP: smoke did not finish, see $RUN/smoke_$ME.log"; exit 4; }
  say "smoke ok: $(grep -h 'model:' "$RUN/smoke_$ME.log" | cut -c12-90) | $(grep -h 'EVAL step' "$RUN/smoke_$ME.log" | tail -1 | cut -c12-) | $(grep -h 'steps/s' "$RUN/smoke_$ME.log" | tail -1 | grep -o '[0-9.]* steps/s') | $(grep -h 'FINAL' "$RUN/smoke_$ME.log" | grep -o 'peak.*')"
  touch "$RUN/smoke_ok_$ME"
fi

pack() {
  ( cd "$RUN" && tar -cf "$LOCAL/results_ln.tar" $(ls rows_*.npz */scores.json */ft_scores.json */val_*.npy */test.npy */ft_*.npy */log.txt ln_driver_*.log 2> /dev/null) ) || return 0
  if [ -f "$DRIVE_DIR/$SLOT" ]; then cat "$LOCAL/results_ln.tar" > "$DRIVE_DIR/$SLOT"; say "results -> slot $SLOT ($(du -h "$LOCAL/results_ln.tar" | cut -f1), sha $(sha256sum "$LOCAL/results_ln.tar" | cut -c1-12))"; fi
}
fit_member() {
  local name=$1 seed=$2; shift 2
  if [ ! -f "$RUN/$name/DONE" ]; then
    say "$name: training (seed $seed) start / resume"
    ln_py fit "${COMMON[@]}" --out "$RUN/$name" --seed "$seed" "$@" "${EXTRA[@]}" >> "$RUN/train_$name.log" 2>&1 || { say "STOP: $name training failed: $(tail -2 "$RUN/train_$name.log" | tr '\n' ' ')"; exit 5; }
    [ -f "$RUN/$name/DONE" ] || { say "STOP: $name ended without the DONE marker, see $RUN/train_$name.log"; exit 5; }
    say "$name: trained; $(grep -h 'EVAL' "$RUN/$name/log.txt" | tail -1 | cut -c12-)"
  fi
}

if [ ! -f "$RUN/$CAL/scores.json" ]; then
  fit_member "$CAL" 951 --tags "$CAL_TAGS" --epochs "$CAL_EPOCHS" --eval-every "${LN_CAL_EVAL:-600}"
  ln_py score "${COMMON[@]}" --out "$RUN/$CAL" --no-test >> "$RUN/train_$CAL.log" 2>&1 || { say "STOP: $CAL scoring failed"; exit 5; }
fi
say "CAL $CAL ($CAL_TAGS, $CAL_EPOCHS passes, clicks only): $(tr -d '\n' < "$RUN/$CAL/scores.json") | by step: $(grep -h 'EVAL' "$RUN/$CAL/log.txt" | sed 's/.*EVAL step //' | tr '\n' ';')"
verdict=$("$PY" - "$RUN/$CAL" "$CAL_MIN" "$CAL_HOLD_MIN" <<'PYEOF'
import json, re, sys
run, vmin, hmin = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
sc = json.load(open(run + "/scores.json"))
vals = [float(m.group(1)) for m in re.finditer(r"EVAL step \d+: val ([0-9.]+)", open(run + "/log.txt").read())]
a = sc["val_fresh"] >= vmin
b = len(vals) < 2 or vals[-1] >= max(vals[:-1]) - 0.001
c = sc.get("hold", 1.0) >= hmin
print(("PASS" if a and b and c else "FAIL") + f": (a) val {sc['val_fresh']:.5f} >= {vmin} {a}; (b) last step {vals[-1] if vals else float('nan'):.5f} vs best earlier {max(vals[:-1]) if len(vals) > 1 else float('nan'):.5f} {b}; (c) hold {sc.get('hold', float('nan')):.5f} >= {hmin} {c}")
PYEOF
)
case $verdict in PASS*) say "CAL gate R42-CAL2 $verdict"; pack ;; *) say "STOP by rule R42-CAL2 $verdict - the full chain is not started"; pack; exit 6 ;; esac
[ "${LN_STAGE:-all}" = cal ] && { say "LN_STAGE=cal: done"; exit 0; }

teacher_ready() { local x; for x in $TEACH; do [ -s "$RUN/$x/train_scores.npy" ] && [ -f "$RUN/$x/scores.json" ] || return 1; done; }
for m in $MEMBERS; do
  n=${m:1}
  case $m in
    t*) fit_member "$m" $((950 + n)) --epochs "$EPOCHS"
        if [ ! -f "$RUN/$m/scores.json" ]; then
          ln_py score "${COMMON[@]}" --out "$RUN/$m" --dump-train >> "$RUN/train_$m.log" 2>&1 || { say "STOP: $m scoring failed: $(tail -2 "$RUN/train_$m.log" | tr '\n' ' ')"; exit 5; }
        fi
        say "$m: $(tr -d '\n' < "$RUN/$m/scores.json")"; pack
        tv=$("$PY" -c "import json; print(json.load(open('$RUN/$m/scores.json'))['val_fresh'])")
        "$PY" -c "import sys; sys.exit(0 if float('$tv') >= float('$T_MIN') else 1)" || { say "STOP by rule R42-T: $m val $tv < $T_MIN - the family is too weak, the chain stops here"; exit 6; } ;;
    s*) until teacher_ready; do say "$m: waiting for the teacher members ($TEACH)"; sleep 600; done
        if [ ! -s "$RUN/teacher.npy" ]; then
          ln_py teacher --members "$(for tm in $TEACH; do printf '%s,' "$RUN/$tm"; done)" --out "$RUN/teacher.tmp.npy" >> "$LOG" 2>&1 || { say "STOP: teacher averaging failed"; exit 5; }
          mv "$RUN/teacher.tmp.npy" "$RUN/teacher.npy"; say "teacher: mean of ($TEACH) written"
        fi
        fit_member "$m" $((960 + n)) --teacher "$RUN/teacher.npy" --kd 0.5 --epochs "$EPOCHS"
        if [ ! -f "$RUN/$m/scores.json" ]; then
          ln_py score "${COMMON[@]}" --out "$RUN/$m" >> "$RUN/train_$m.log" 2>&1 || { say "STOP: $m scoring failed"; exit 5; }
        fi
        say "$m: $(tr -d '\n' < "$RUN/$m/scores.json")"; pack
        if [ ! -f "$RUN/$m/ft_scores.json" ]; then
          ln_py ft "${COMMON[@]}" --out "$RUN/$m" "${FT_EXTRA[@]}" >> "$RUN/train_$m.log" 2>&1 || { say "STOP: $m fine-tune failed: $(tail -2 "$RUN/train_$m.log" | tr '\n' ' ')"; exit 5; }
        fi
        say "$m fine-tune: $(tr -d '\n' < "$RUN/$m/ft_scores.json")"; pack ;;
    *) say "STOP: unknown member $m"; exit 2 ;;
  esac
done
say "LN ALL DONE ($MEMBERS)"
