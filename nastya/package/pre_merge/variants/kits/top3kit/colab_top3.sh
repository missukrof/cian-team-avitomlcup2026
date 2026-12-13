#!/usr/bin/env bash
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
ARM=${TOP3_ARM:?set TOP3_ARM=TAG:SEED:X2, e.g. rdx_s82:82:1}
IFS=: read -r TAG SEED X2 <<< "$ARM"
[[ "$TAG" =~ ^[a-z][a-z0-9_]+$ && "$SEED" =~ ^[0-9]+$ && "$X2" =~ ^[01]$ ]] || { echo "bad TOP3_ARM=$ARM"; exit 2; }
PROFILE=${TOP3_PROFILE:-pg}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/top3work}
RUN=${E11X_RUN:-$DRIVE_DIR/run_top3_$TAG}
TEACHER=${TOP3_TEACHER:-new5}; KD=0; KD_DEEP=0; EXTRA=()
case "$PROFILE" in
  base) : ;;
  rd025) EXTRA+=(--click_order_power 0.25 --click_order_floor 0.02) ;;
  rd05) EXTRA+=(--click_order_power 0.5 --click_order_floor 0.02) ;;
  rd)   EXTRA+=(--click_order_power 1.0 --click_order_floor 0.02) ;;
  rd2)  EXTRA+=(--click_order_power 2.0 --click_order_floor 0.02) ;;
  pg)   EXTRA+=(--pos_domain_gate) ;;
  pgrd05) EXTRA+=(--pos_domain_gate --click_order_power 0.5 --click_order_floor 0.02) ;;
  kx)   KD=0.5; KD_DEEP=0 ;;
  kdx)  KD=0.5; KD_DEEP=0.5 ;;
  rdkx) KD=0.5; KD_DEEP=0; EXTRA+=(--click_order_power 1.0 --click_order_floor 0.02) ;;
  pgkx) KD=0.5; KD_DEEP=0; EXTRA+=(--pos_domain_gate) ;;
  *) echo "bad TOP3_PROFILE=$PROFILE"; exit 2 ;;
esac
KD=${TOP3_KD:-$KD}; KD_DEEP=${TOP3_KD_DEEP:-$KD_DEEP}
DRAWS=${E11XS_DRAWS:-5}
DEVICE=${E11X_DEVICE:-cuda}
DRY=${E11X_DRY:-0}
REF=${E11X_REF:-$KIT/ref/result_e11_s82.json}
TABLE=${E11X_TABLE:-$KIT/train_dom.parquet}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/top3_driver.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
stop_file() { [ -f "$RUN/STOP" ] && { say "STOP file found - ending"; exit 0; }; return 0; }

if [ "$DEVICE" = cuda ]; then gpu=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1); else gpu="none, 99999, 0.0"; fi
mem=$(echo "$gpu" | awk -F', ' '{print $2}'); cc=$(echo "$gpu" | awk -F', ' '{print $3}')
say "GPU: $gpu; RAM $(free -g 2> /dev/null | awk '/Mem/{print $2}') GB; disk $(df -Pm "$LOCAL" | awk 'NR==2{print $4}') MB free; arm $TAG seed $SEED X2 $X2 profile $PROFILE teacher $TEACHER kd $KD deep $KD_DEEP extra ${EXTRA[*]}"
[ "$DEVICE" != cuda ] || [ "${mem:-0}" -ge 39000 ] || { say "STOP: E11 needs a card with >= 40 GB (A100 / H100 / RTX PRO 6000); this one has $mem MiB"; exit 2; }
PY=${E11X_PY:-$LOCAL/venv/bin/python}
if [ -z "${E11X_PY:-}" ]; then
  if [ "${cc%%.*}" -ge 10 ]; then torch_pin=2.7.1; index=https://download.pytorch.org/whl/cu128; else torch_pin=2.6.0; index=https://download.pytorch.org/whl/cu124; fi
  if [ ! -x "$PY" ]; then pip -q install uv; uv venv -q --python 3.12 "$LOCAL/venv"; fi
  if ! "$PY" -c "import torch; x = torch.ones(64, 64, device='cuda'); assert float((x @ x).sum()) == 64 ** 3" > /dev/null 2>&1; then
    say "venv: torch $torch_pin ($index)"
    command -v uv > /dev/null || pip -q install uv
    uv pip install -q --python "$PY" "torch==$torch_pin" --index-url "$index"
    uv pip install -q --python "$PY" numpy==1.26.4 polars==1.14.0 click pytest
  fi
fi
"$PY" -c "import torch, numpy, polars; print('torch', torch.__version__, 'numpy', numpy.__version__, 'polars', polars.__version__)" | tee -a "$LOG" \
  || { say "STOP: the venv does not import torch / numpy / polars"; exit 2; }

DATA=${E11X_DATA:-$LOCAL/competition}; STORE=${E11X_STORE:-$LOCAL/store}
if [ "$DRY" != 1 ]; then
  for s in train val test; do
    if [ ! -s "$DATA/$s/item_embeddings/data.memmap" ]; then
      say "raw data: item tables of $s"; mkdir -p "$DATA/$s"; cp -r "$DRIVE_DIR/competition/$s/item_embeddings" "$DATA/$s/" || { say "STOP: no $DRIVE_DIR/competition/$s"; exit 2; }
    fi
  done
  if [ ! -f "$STORE/.agepop_done" ]; then
    [ -f "$DRIVE_DIR/s10_store.tar" ] || { say "STOP: no $DRIVE_DIR/s10_store.tar"; exit 2; }
    say "store: extracting s10_store.tar (stores + POP6 + aged POP6)"; tar -xf "$DRIVE_DIR/s10_store.tar" -C "$LOCAL" || { say "STOP: s10_store.tar"; exit 2; }
  fi
  [ -f "$STORE/.crosspop_done" ] && [ -f "$STORE/.agepop_done" ] || { say "STOP: the store is incomplete (no crosspop / agepop markers)"; exit 2; }
fi
export V2_DATA=$DATA V2_STORE=$STORE V2_ART=$RUN/art PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$KIT/avito-ranker-v8:$KIT/env/crosspop/avito-ranker-v7:$KIT/env/relations/avito-ranker-v2:$KIT
mkdir -p "$V2_ART"
say "data ok: item tables $(du -sh "$DATA" 2> /dev/null | cut -f1), store $(du -sh "$STORE" 2> /dev/null | cut -f1)"

SRC=$LOCAL/e11_s82; mkdir -p "$SRC"
if [ "$DRY" != 1 ]; then
  if [ ! -s "$SRC/model_e11_s82.pt" ] || [ ! -s "$SRC/e5_e11_s82_hold.parquet" ]; then
    tar -xf "$DRIVE_DIR/slot_e11s82_results.tar" -C "$SRC" model_e11_s82.pt e5_e11_s82_hold.parquet SHA256SUMS_sf || { say "STOP: slot_e11s82_results.tar"; exit 2; }
    ( cd "$SRC" && grep -E " (model_e11_s82.pt|e5_e11_s82_hold.parquet)$" SHA256SUMS_sf | sha256sum -c --quiet ) || { say "STOP: baseline model files fail checksum"; exit 2; }
  fi
  INIT=$SRC/model_e11_s82.pt
fi
if [ ! -f "$STORE/domain_e11.json" ]; then
  "$PY" -m avito_ranker_v8.domain e11 "$TABLE" --col pc --order_col p --order_name e11 --holdout "${E11X_HOLDOUT:-30000}" \
    --hold_min 0.9 --hold_name e11 ${E11X_DOMAIN_EXTRA:-} > "$RUN/e11_tables.log" 2>&1 || { say "STOP: E11 tables failed, see $RUN/e11_tables.log"; exit 3; }
fi
if [ "$DRY" != 1 ]; then
  "$PY" - "$STORE" "$SRC/e5_e11_s82_hold.parquet" "$KIT/ref/logs/domain_e11.json" <<'PYEOF' >> "$LOG" 2>&1 || { say "STOP: hold-out differs from baseline; training would include validation feeds"; exit 3; }
import json, sys
from pathlib import Path
import numpy as np, polars as pl
st, ref_hold, ref_json = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text())
current_holdout = np.sort(np.concatenate([np.load(st / f"train_{t}_{t + 32}" / "feeds.npz")["feed_id"][np.load(st / f"train_{t}_{t + 32}" / "hold_e11.npy")]
                               for t in range(0, 512, 32)]).astype(np.int64))
ref_holdout = np.sort(pl.read_parquet(ref_hold, columns=["feed_id"])["feed_id"].unique().to_numpy().astype(np.int64))
mine = json.loads((st / "domain_e11.json").read_text())
same_json = mine["holdout"] == ref_json["holdout"] and mine["stores"] == ref_json["stores"]
print(f"hold-out: current {len(current_holdout)} feeds, baseline {len(ref_holdout)}, equal {np.array_equal(current_holdout, ref_holdout)}; domain tables equal to s82's: {same_json}")
sys.exit(0 if np.array_equal(current_holdout, ref_holdout) and same_json else 1)
PYEOF
  say "hold-out and domain tables match baseline"
fi

CACHE=${E12_TEACHER_CACHE:-$DRIVE_DIR/teacher_cache_$TEACHER}
NEED=$("$PY" -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))['train']))" "$REF")
if [ "$KD" != 0 ] && [ "$KD" != 0.0 ]; then
for st in $NEED; do
  [ -d "$STORE/$st" ] || { say "STOP: no store $st"; exit 3; }
  if [ ! -s "$STORE/$st/teacher_$TEACHER.npy" ]; then
    [ -s "$CACHE/$st.npy" ] && [ -s "$CACHE/$st.json" ] || { say "STOP: no $CACHE/$st.npy - the teacher is not rebuilt here"; exit 3; }
    cp "$CACHE/$st.npy" "$STORE/$st/teacher_$TEACHER.npy.tmp" && mv "$STORE/$st/teacher_$TEACHER.npy.tmp" "$STORE/$st/teacher_$TEACHER.npy"
    cp "$CACHE/$st.json" "$STORE/$st/teacher_$TEACHER.json"
  fi
done
if [ "$DRY" != 1 ]; then
  "$PY" "$KIT/fingerprint.py" check "$KIT/store_fingerprint.json" "$TEACHER" > "$RUN/fingerprint.log" 2>&1 \
    || { say "STOP: the Colab store / teacher differs from the hub reference: $(head -4 "$RUN/fingerprint.log" | tr '\n' ' ')"; exit 3; }
fi
for st in $NEED; do [ -s "$STORE/$st/teacher_$TEACHER.npy" ] || { say "STOP: $st has no teacher_$TEACHER.npy"; exit 3; }; done
say "teacher $TEACHER: $(echo $NEED | wc -w) train stores; $(tail -1 "$RUN/fingerprint.log" 2> /dev/null)"
else
  say "teacher disabled for profile $PROFILE"
fi

if [ "$X2" = 1 ] && [ ! -f "$STORE/x2cand_x2f.json" ]; then
  rows=$("$PY" -c "import numpy as np, glob; print(sum(int(np.load(f)['c_off'][-1]) for f in glob.glob('$STORE/train_*/feeds.npz')))")
  need=$(( rows * 41 * 2 * DRAWS / 1048576 + ${E11XS_DISK_MARGIN:-8000} )); free=$(df -Pm "$STORE" | awk 'NR==2{print $4}')
  [ "$free" -ge "$need" ] || { say "STOP: the X2 files need ~$need MB on the local disk, $free MB free (set E11XS_DRAWS lower, e.g. 3)"; exit 3; }
  say "X2 columns: building $DRAWS pool draws over $rows train rows (~$((need / 1024)) GB of $((free / 1024)) GB free)"
  "$PY" -m avito_ranker_v8.x2cand x2f --table "$TABLE" --hold e11 --draws "$DRAWS" --device "$DEVICE" ${E11X_X2CAND_EXTRA:-} \
    > "$RUN/x2cand.log" 2>&1 || { say "STOP: x2cand failed, see $RUN/x2cand.log"; exit 3; }
fi
[ "$X2" = 1 ] && say "X2 columns: $(grep -h 'covered' "$RUN/x2cand.log" | grep -E 'val/|val_k4|val_k7|test/|train_480_512/train_e' | sed 's/.*\] //' | tr '\n' ';' | cut -c1-700)"

[ "$DRY" = 1 ] && touch "$RUN/tests_ok"
if [ ! -f "$RUN/tests_ok" ]; then
  ( cd "$KIT/avito-ranker-v8" && V2_STORE= V2_ART= V2_DATA= "$PY" -m pytest -q -p no:cacheprovider tests/test_e11.py tests/test_e11x.py tests/test_teacher_ow.py tests/test_accum_exact.py tests/test_top3_domain.py ) \
    > "$RUN/tests_e11.log" 2>&1 || { say "STOP: E11 tests failed: $(tail -3 "$RUN/tests_e11.log" | tr '\n' ' ')"; exit 3; }
  ( cd "$KIT" && "$PY" -m pytest -q -p no:cacheprovider ln/tests/test_x2.py ) > "$RUN/tests_x2.log" 2>&1 \
    || { say "STOP: X2 engine tests failed: $(tail -3 "$RUN/tests_x2.log" | tr '\n' ' ')"; exit 3; }
  say "tests: $(tail -1 "$RUN/tests_e11.log") | X2 engine: $(tail -1 "$RUN/tests_x2.log")"; touch "$RUN/tests_ok"
fi

args_of() {
  "$PY" - "$REF" "$@" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1])); tag, extra = sys.argv[2], sys.argv[3:]
skip = {"predict_e4", "init_e4", "tag", "resume", "stop_at", "workers", "proc_workers", "device", "max_steps", "max_feeds", "train",
        "predict_dom", "accum", "seed", "teacher", "kd", "kd_mix", "kd_deep", "xcand", "xcand_epochs", "x2_exports"}                              # full run: cycles / lr / warm-up / eval / checkpoint intervals of s82
out = []
for t in r["train"]:
    out += ["--train", t]
from avito_ranker_v8 import train as T
ap = T.parser()
for act in ap._actions:
    k = act.dest
    if k in skip or k == "help" or k not in r:
        continue
    v = r[k]
    if k == "cycles" and isinstance(v, dict):                # the result json keeps per-cycle metrics under 'cycles' (c1..cK): K = len
        v = len(v)
    if isinstance(v, dict):
        raise SystemExit(f"args_of: dict value for --{k} in the reference json")
    if act.nargs == 0:                                        # store_true
        if v:
            out.append(act.option_strings[0])
    elif v is None:
        continue
    elif isinstance(v, list):
        out += [act.option_strings[0]] + [str(x) for x in v]
    else:
        out += [act.option_strings[0], str(v)]
out += ["--tag", tag] + extra
print("\n".join(out))
PYEOF
}
TINY=()
[ "$DRY" = 1 ] && read -r -a TINY <<< "${E11X_TINY:-}"
COMMON_X=(--workers 6 --device "$DEVICE" --score_test --seed "$SEED" "${EXTRA[@]}")
if [ "$KD" != 0 ] && [ "$KD" != 0.0 ]; then
  COMMON_X+=(--teacher "$TEACHER" --kd "$KD" --kd_mix --kd_deep "$KD_DEEP")
fi
[ "$X2" = 1 ] && COMMON_X+=(--xcand x2f --xcand_epochs "$DRAWS" --x2_exports)
ACCUM=$(cat "$RUN/accum" 2> /dev/null || echo "${E11X_ACCUM:-1}")
run_arm() {
  local tag=$1; shift
  stop_file
  if [ -f "$V2_ART/result_$tag.json" ] && grep -q FINAL "$RUN/train_$tag.log" 2> /dev/null; then say "$tag: done earlier"; return 0; fi
  mapfile -t A < <(args_of "$tag" "${COMMON_X[@]}" "$@" "${TINY[@]}")
  [ "${#A[@]}" -gt 20 ] || { say "STOP: could not build the arguments of $tag"; exit 4; }
  for try in 1 2 3 4; do
    say "$tag: training (try $try, accum $ACCUM): ${A[*]: -24}"
    "$PY" -m avito_ranker_v8.train "${A[@]}" --accum "$ACCUM" --resume >> "$RUN/train_$tag.log" 2>&1
    grep -q "FINAL" "$RUN/train_$tag.log" && break
    tail -60 "$RUN/train_$tag.log" | grep -qi "out of memory" || { say "$tag FAILED: $(tail -3 "$RUN/train_$tag.log" | tr '\n' ' ' | cut -c1-500)"; return 1; }
    ACCUM=$((ACCUM + 1)); echo "$ACCUM" > "$RUN/accum"; say "$tag: CUDA out of memory - resume with accum $ACCUM (exact accumulation: the same steps)"
  done
  grep -q "FINAL" "$RUN/train_$tag.log" || { say "$tag FAILED after 4 tries"; return 1; }
  say "$tag: $(grep -h 'FINAL' "$RUN/train_$tag.log" | tail -1 | cut -c1-200) | $(grep -h 'hold-out e5' "$RUN/train_$tag.log" | tr '\n' ' ' | cut -c1-700)"
  pack "$tag"
}
pack() {
  local tag=$1 slot=$DRIVE_DIR/slot_top3_$1.tar tmp=$LOCAL/top3_$1.tar extra=(domain_e11.json)
  [ "$X2" = 1 ] && extra+=(x2cand_x2f_hold.parquet x2cand_x2f.json)
  local files=(e5_"$tag"_*.parquet e5c_"$tag"_*.parquet e5j_"$tag"_*.parquet "result_$tag.json")
  ( cd "$V2_ART" && tar -cf "$tmp" "${files[@]}" -C "$STORE" "${extra[@]}" ) || { say "STOP: result packing failed"; return 1; }
  tar -tf "$tmp" > "$RUN/result_files.txt" || { say "STOP: result archive is unreadable"; return 1; }
  for req in "result_$tag.json" "e5_${tag}_val.parquet" "e5c_${tag}_val.parquet" "e5j_${tag}_val.parquet" "e5_${tag}_test.parquet"; do
    grep -qx "$req" "$RUN/result_files.txt" || { say "STOP: result archive lacks $req"; return 1; }
  done
  sha256sum "$tmp" > "$tmp.sha256"
  if [ -f "$slot" ]; then
    cp "$tmp" "$slot.tmp" && mv "$slot.tmp" "$slot"
    cp "$tmp.sha256" "$slot.sha256"
    say "$tag -> $(basename "$slot") ($(du -h "$tmp" | cut -f1), sha $(cut -c1-16 "$tmp.sha256"))"
  else say "$tag: no slot $slot (results stay in $V2_ART)"; fi
  [ -f "$DRIVE_DIR/slot_top3_${tag}_logs.tar" ] && ( cd "$RUN" && tar -cf - *.log result_files.txt 2> /dev/null ) > "$DRIVE_DIR/slot_top3_${tag}_logs.tar"
  return 0
}

if [ ! -f "$RUN/smoke_ok" ]; then
  rm -f "$V2_ART"/*smoke_e12*
  mapfile -t A < <(args_of smoke_e12 "${COMMON_X[@]}" --cycles 2 --warmup 5 --eval_every 100000 --ckpt_every 100000 "${TINY[@]}")
  B=(); skipnext=0
  for x in "${A[@]}"; do if [ $skipnext = 1 ]; then skipnext=0; continue; fi; [ "$x" = --train ] && { skipnext=1; continue; }; B+=("$x"); done
  "$PY" -m avito_ranker_v8.train "${B[@]}" --train "${E11X_SMOKE_STORE:-train_0_32}" --max_steps "${E11X_SMOKE_STEPS:-40}" --accum "$ACCUM" \
    > "$RUN/smoke.log" 2>&1 || { say "STOP: smoke failed: $(tail -3 "$RUN/smoke.log" | tr '\n' ' ' | cut -c1-500)"; exit 5; }
  want=("cool-down from step" "CYCLE 2" "FINAL (ema)")
  [ "$KD" != 0 ] && [ "$KD" != 0.0 ] && want+=("teacher $TEACHER kd $KD (mix True, deep $KD_DEEP")
  case "$PROFILE" in rd025|rd05|rd|rd2|pgrd05|rdkx) want+=("TOP3 click-domain weighting") ;; esac
  case "$PROFILE" in pg|pgrd05|pgkx) want+=("TOP3 position nuisance") ;; esac
  [ "$X2" = 1 ] && want+=("xcand x2f" "val_k4: X2 columns xcand_x2f_k4" "val_k7: X2 columns xcand_x2f_k7" "hold-out e5 hpub x2off")
  for w in "${want[@]}"; do
    grep -q "$w" "$RUN/smoke.log" || { say "STOP: smoke log lacks «$w»"; exit 5; }
  done
  say "smoke ok: $(grep -h 'CYCLE 2' "$RUN/smoke.log" | sed 's/.*\] //' | cut -c1-160)"
  rm -f "$V2_ART"/*smoke_e12*; touch "$RUN/smoke_ok"
fi
run_arm "$TAG" || exit 6
say "TOP3 DONE ($TAG seed $SEED X2 $X2 profile $PROFILE)"
