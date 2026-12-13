#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/s10work}
RUN=${CF_RUN:-$DRIVE_DIR/run_cf}
ARMS=${CF_ARMS:-"cfx cfo"}
SLOT=${CF_SLOT:-slot_cf_results.tar}
ME=${CF_CARD:-a}
DEVICE=${CF_DEVICE:-cuda}
EPOCHS=${CF_EPOCHS:-10}; SEED=${CF_SEED:-951}
SAVE_TABLES=${CF_SAVE_TABLES:-0}
read -r -a EXTRA <<< "${CF_EXTRA:-}"
read -r -a EMB_EXTRA <<< "${CF_EMB_EXTRA:-}"
read -r -a TW_EXTRA <<< "${CF_TW_EXTRA:-}"
read -r -a AU_EXTRA <<< "${CF_AU_EXTRA:-}"
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/cf_driver_$ME.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

if [ "$DEVICE" = cuda ]; then gpu=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1); else gpu="none (dry run), 99999, 0.0"; fi
mem=$(echo "$gpu" | awk -F', ' '{print $2}'); cc=$(echo "$gpu" | awk -F', ' '{print $3}')
say "GPU: $gpu; RAM $(free -g 2> /dev/null | awk '/Mem/{print $2}') GB; disk $(df -Pm "$LOCAL" | awk 'NR==2{print $4}') MB free; arms: $ARMS"
[ "${mem:-0}" -ge 39000 ] || { say "STOP: needs a card with >= 40 GB; this one has ${mem} MiB"; exit 2; }
HOST=(); [ "${mem:-0}" -ge 90000 ] || { HOST=(--host-data); say "card below 90 GB: LN stores / item tables in host memory (--host-data)"; }
PY=${CF_PY:-$LOCAL/venv/bin/python}
if [ "${cc%%.*}" -ge 10 ]; then torch_pin=2.7.1; index=https://download.pytorch.org/whl/cu128
else torch_pin=2.6.0; index=https://download.pytorch.org/whl/cu124; fi
cuda_ok() { [ "$DEVICE" != cuda ] || "$PY" -c "import torch; x = torch.ones(64, 64, device='cuda'); assert float((x @ x).sum()) == 64 ** 3" > /dev/null 2>&1; }
if [ -z "${CF_PY:-}" ] && [ ! -x "$PY" ]; then pip -q install uv; uv venv -q --python 3.12 "$LOCAL/venv"; fi
if [ -n "${CF_PY:-}" ]; then cuda_ok || { say "STOP: $PY cannot run a CUDA kernel on this card ($gpu)"; exit 2; }
elif ! cuda_ok; then
  say "venv: installing torch $torch_pin ($index) for compute capability $cc"
  command -v uv > /dev/null || pip -q install uv
  uv pip install -q --python "$PY" "torch==$torch_pin" --index-url "$index"
  uv pip install -q --python "$PY" numpy==1.26.4 pytest lightgbm polars==1.14.0
  cuda_ok || { say "STOP: torch in $LOCAL/venv cannot run a CUDA kernel on this card ($gpu)"; exit 2; }
fi
"$PY" -c "import pytest" 2> /dev/null || { [ -z "${CF_PY:-}" ] && uv pip install -q --python "$PY" pytest; } || { say "STOP: no pytest in $PY"; exit 2; }
"$PY" -c "import lightgbm, polars" 2> /dev/null || { [ -z "${CF_PY:-}" ] && uv pip install -q --python "$PY" lightgbm polars==1.14.0; } || say "NOTE: no lightgbm / polars in $PY"
"$PY" -c "import torch, numpy; print('torch', torch.__version__, torch.cuda.get_device_name() if '$DEVICE' == 'cuda' else 'cpu', 'numpy', numpy.__version__)" | tee -a "$LOG"

DATA=${CF_DATA:-$LOCAL/competition}
emb_ok() { for s in train val test; do [ -s "$DATA/$s/item_embeddings/data.memmap" ] && [ -s "$DATA/$s/item_embeddings/data.meta" ] || return 1; done; }
if ! emb_ok; then
  if [ -f "$DRIVE_DIR/competition.tar" ]; then say "raw data: extracting the item tables from competition.tar"; tar -xf "$DRIVE_DIR/competition.tar" -C "$LOCAL" --wildcards '*item_embeddings*'
  elif [ -d "$DRIVE_DIR/competition" ]; then
    say "raw data: copying the item tables"
    for s in train val test; do mkdir -p "$DATA/$s"; cp -r "$DRIVE_DIR/competition/$s/item_embeddings" "$DATA/$s/"; done
  else say "STOP: no $DRIVE_DIR/competition(.tar)"; exit 2; fi
  emb_ok || { say "STOP: item tables are incomplete in $DATA"; exit 2; }
fi
STORE=${CF_STORE:-$LOCAL/store}
TAGS_ALL="$(for t in $(seq 0 32 480); do printf 'train_%s_%s ' "$t" $((t + 32)); done)val test"
store_ok() { for d in $TAGS_ALL; do [ -s "$STORE/$d/feeds.npz" ] && [ -s "$STORE/$d/cand.npz" ] && [ -s "$STORE/$d/hist.npz" ] || return 1; done; }
if ! store_ok; then
  [ -f "$DRIVE_DIR/s10_store.tar" ] || { say "STOP: no $DRIVE_DIR/s10_store.tar"; exit 2; }
  say "stores: extracting feeds / cand / hist from s10_store.tar"
  tar -xf "$DRIVE_DIR/s10_store.tar" -C "$LOCAL" --wildcards '*/feeds.npz' '*/cand.npz' '*/hist.npz'
  store_ok || { say "STOP: stores are incomplete in $STORE"; exit 2; }
fi
hitem_ok() { for d in $TAGS_ALL; do [ -s "$STORE/$d/hitem.npy" ] || return 1; done; }
if ! hitem_ok; then
  if [ -f "$DRIVE_DIR/cf_hitem.tar" ]; then
    say "hitem: extracting cf_hitem.tar"; tar -xf "$DRIVE_DIR/cf_hitem.tar" -C "$STORE"
  else
    imp=""; for s in train val test; do [ -d "$DATA/$s/impressions" ] || imp="missing"; done
    if [ -n "$imp" ]; then
      if [ -d "$DRIVE_DIR/competition/train/impressions" ]; then
        say "hitem: copying the raw impressions (~20 GB)"; for s in train val test; do mkdir -p "$DATA/$s"; cp -r "$DRIVE_DIR/competition/$s/impressions" "$DATA/$s/"; done
      elif [ -f "$DRIVE_DIR/competition.tar" ]; then
        say "hitem: extracting the raw impressions from competition.tar"; tar -xf "$DRIVE_DIR/competition.tar" -C "$LOCAL" --wildcards '*impressions*'
      else say "STOP: no history item ids: put cf_hitem.tar (hub: tar of store/<tag>/hitem.npy) or competition/<part>/impressions on Drive"; exit 2; fi
    fi
    "$PY" -c "import polars" 2> /dev/null || uv pip install -q --python "$PY" polars==1.14.0
    say "hitem: building <tag>/hitem.npy from the impressions (ln/build_hitem.py checks the alignment event by event)"
    PYTHONPATH=$KIT "$PY" "$KIT/ln/build_hitem.py" --store "$STORE" --data "$DATA" >> "$RUN/hitem_$ME.log" 2>&1 || { say "STOP: build_hitem failed, see $RUN/hitem_$ME.log"; exit 2; }
  fi
  hitem_ok || { say "STOP: hitem.npy still missing for some store"; exit 2; }
fi
say "data ok: item tables $(du -sh "$DATA" | cut -f1), stores $(du -sh "$STORE" | cut -f1)"

[ -d "$RUN/code/ln" ] || { mkdir -p "$RUN/code"; cp -r "$KIT/ln" "$KIT/cf" "$RUN/code/"; }
( cd "$KIT" && find ln cf -name '*.py' | sort | xargs sha256sum ) > "$LOCAL/kit_code_cf.sha"
( cd "$RUN/code" && find ln cf -name '*.py' | sort | xargs sha256sum ) > "$LOCAL/run_code_cf.sha"
cmp -s "$LOCAL/kit_code_cf.sha" "$LOCAL/run_code_cf.sha" || say "NOTE: the code in $RUN/code differs from this kit - the chain keeps the code it started with"
ASSETS=$LOCAL/cf_assets; mkdir -p "$ASSETS"; [ -s "$ASSETS/rand_p.npz" ] || cp "$KIT/ln/assets/rand_p.npz" "$ASSETS/"
mkdir -p "$LOCAL/tmp"
export PYTHONPATH=$RUN/code PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR=$LOCAL/tmp
COMMON=(--store "$STORE" --data "$DATA" --assets "$ASSETS" --device "$DEVICE")

if [ ! -f "$RUN/tests_ok_$ME" ]; then
  ( cd "$RUN/code" && env -u OMP_NUM_THREADS -u MKL_NUM_THREADS "$PY" -m pytest -q -p no:cacheprovider --basetemp "$LOCAL/pytest_tmp" cf/tests ln/tests/test_ln.py ) > "$RUN/tests_$ME.log" 2>&1 \
    || { say "STOP: tests failed, see $RUN/tests_$ME.log: $(tail -3 "$RUN/tests_$ME.log" | tr '\n' ' ')"; exit 3; }
  say "tests: $(tail -1 "$RUN/tests_$ME.log")"; touch "$RUN/tests_ok_$ME"
fi

TAB=$LOCAL/cf_tables; mkdir -p "$TAB"
table() {
  local name=$1; shift
  mkdir -p "$RUN/tables"
  local lock="$RUN/tables/$name.building"
  while [ "$SAVE_TABLES" = 1 ] && [ ! -s "$RUN/tables/$name" ] && [ ! -s "$TAB/$name" ] && [ -f "$lock" ] && [ "$(cat "$lock")" != "$ME" ] \
        && [ $(( $(date +%s) - $(stat -c %Y "$lock" 2> /dev/null || stat -f %m "$lock") )) -lt 10800 ]; do
    say "table $name: card $(cat "$lock") is building it - waiting"; sleep 300
  done
  if [ ! -s "$TAB/$name" ] && [ -s "$RUN/tables/$name" ]; then cp "$RUN/tables/$name" "$TAB/$name"; fi
  if [ ! -s "$TAB/$name" ]; then
    [ "$SAVE_TABLES" = 1 ] && echo "$ME" > "$lock"
    say "table $name: building"
    "$PY" "$@" >> "$RUN/tables_$ME.log" 2>&1 || { rm -f "$lock"; say "STOP: table $name failed: $(tail -3 "$RUN/tables_$ME.log" | tr '\n' ' ')"; exit 4; }
    [ -s "$TAB/$name" ] || { rm -f "$lock"; say "STOP: table $name was not written"; exit 4; }
    if [ "$SAVE_TABLES" = 1 ]; then cp "$TAB/$name" "$RUN/tables/$name.tmp" && mv "$RUN/tables/$name.tmp" "$RUN/tables/$name"; fi
    rm -f "$lock"
  fi
  say "table $name: $(du -h "$TAB/$name" | cut -f1)"
}
table cf_dir.pt -m cf.embed --store "$STORE" --data "$DATA" --out "$TAB" --preset dir --device "$DEVICE" "${EMB_EXTRA[@]}"
table cf_sym.pt -m cf.embed --store "$STORE" --data "$DATA" --out "$TAB" --preset sym --device "$DEVICE" "${EMB_EXTRA[@]}"
table covis.pt -m cf.covis --store "$STORE" --out "$TAB" --device "$DEVICE"
table twins.pt -m cf.twins --store "$STORE" --data "$DATA" --tables "$TAB/cf_dir.pt" --out "$TAB" --device "$DEVICE" "${TW_EXTRA[@]}"
table audience.pt -m cf.audience --store "$STORE" --out "$TAB" --device "$DEVICE" "${AU_EXTRA[@]}"
grep -h "eval\|rotations\|covis corpus\|vocabulary:" "$TAB"/embed_*.log 2> /dev/null | tail -12 | sed 's/^/    /' | tee -a "$LOG"
grep -h "share with a twin\|audience corpus .: profiles\|period slice\|saved" "$RUN/tables_$ME.log" 2> /dev/null | tail -14 | sed 's/^/    /' | tee -a "$LOG"
CF_T="$TAB/cf_dir.pt,$TAB/cf_sym.pt"; CF_C="$TAB/covis.pt"; CF_W="--cf-twins $TAB/twins.pt --cf-audience $TAB/audience.pt"
[ -s "$LOCAL/tables.sha" ] || ( cd "$TAB" && sha256sum cf_dir.pt cf_sym.pt covis.pt twins.pt audience.pt ) > "$LOCAL/tables.sha"
TSHA=$(sha256sum < "$LOCAL/tables.sha" | cut -c1-16)
say "tables fingerprint $TSHA"

arm_flags() {
  case $1 in
    cfx) echo "--cf $CF_T --cf-covis $CF_C $CF_W --cf-period --cf-drop auto" ;;
    cfo) echo "--cf $CF_T --cf-covis $CF_C $CF_W --cf-period --cf-drop auto --cf-only" ;;
    cfe) echo "--cf $CF_T --cf-twins $TAB/twins.pt --cf-drop auto" ;;
    cfc) echo "--cf-covis $CF_C --cf-twins $TAB/twins.pt --cf-period --cf-drop auto" ;;
    *) return 1 ;;
  esac
}

if [ ! -f "$RUN/smoke_ok_$ME" ]; then
  rm -rf "$LOCAL/cf_smoke"
  read -r -a F <<< "$(arm_flags cfx)"
  "$PY" -m ln.train fit "${COMMON[@]}" "${HOST[@]}" --out "$LOCAL/cf_smoke" --tags train_448_480 --max-steps "${CF_SMOKE_STEPS:-400}" \
    --eval-every 1000000 --ckpt-every 1000000 --epochs 1 "${F[@]}" "${EXTRA[@]}" > "$RUN/smoke_$ME.log" 2>&1 \
    || { say "STOP: smoke failed, see $RUN/smoke_$ME.log: $(tail -2 "$RUN/smoke_$ME.log" | tr '\n' ' ')"; exit 5; }
  grep -q "FINAL" "$RUN/smoke_$ME.log" && grep -q "CF table dir" "$RUN/smoke_$ME.log" && grep -q "CF co-visitation" "$RUN/smoke_$ME.log" \
    && grep -q "CF twins" "$RUN/smoke_$ME.log" && grep -q "CF audience" "$RUN/smoke_$ME.log" && grep -q "CF cold simulation (auto)" "$RUN/smoke_$ME.log" \
    || { say "STOP: smoke did not finish with the CF inputs, see $RUN/smoke_$ME.log"; exit 5; }
  say "smoke: $(grep -h 'CF cold simulation\|CF twins\|CF audience\|GiB on' "$RUN/smoke_$ME.log" | cut -c12-220 | tr '\n' ';')"
  say "smoke ok: $(grep -h 'model:' "$RUN/smoke_$ME.log" | cut -c12-100) | $(grep -h 'EVAL step' "$RUN/smoke_$ME.log" | tail -1 | cut -c12-) | $(grep -h 'steps/s' "$RUN/smoke_$ME.log" | tail -1 | grep -o '[0-9.]* steps/s') | $(grep -h 'FINAL' "$RUN/smoke_$ME.log" | grep -o 'peak.*')"
  touch "$RUN/smoke_ok_$ME"
fi

pack() {
  ( cd "$RUN" && tar -cf "$LOCAL/results_cf.tar" $(ls rows_*.npz */scores.json */val_*.npy */test.npy */hold_*.np? */log.txt cf_driver_*.log tables_*.log 2> /dev/null) ) || return 0
  if [ -f "$DRIVE_DIR/$SLOT" ]; then cat "$LOCAL/results_cf.tar" > "$DRIVE_DIR/$SLOT"; say "results -> slot $SLOT ($(du -h "$LOCAL/results_cf.tar" | cut -f1), sha $(sha256sum "$LOCAL/results_cf.tar" | cut -c1-12))"; fi
}

for arm in $ARMS; do
  F_STR=$(arm_flags "$arm") || { say "STOP: unknown arm $arm"; exit 2; }
  read -r -a F <<< "$F_STR"
  if [ -d "$RUN/$arm" ] && [ ! -f "$RUN/$arm/scores.json" ] && [ "$(cat "$RUN/$arm/TABLES.sha" 2> /dev/null)" != "$TSHA" ]; then
    say "$arm: started with tables $(cat "$RUN/$arm/TABLES.sha" 2> /dev/null || echo '?'), this session has $TSHA - restarting the arm from scratch"
    rm -rf "$RUN/$arm"
  fi
  mkdir -p "$RUN/$arm"; [ -f "$RUN/$arm/TABLES.sha" ] || echo "$TSHA" > "$RUN/$arm/TABLES.sha"
  if [ ! -f "$RUN/$arm/DONE" ]; then
    say "$arm: training (seed $SEED, $EPOCHS passes) start / resume: $F_STR"
    "$PY" -m ln.train fit "${COMMON[@]}" "${HOST[@]}" --out "$RUN/$arm" --seed "$SEED" --epochs "$EPOCHS" "${F[@]}" "${EXTRA[@]}" >> "$RUN/train_$arm.log" 2>&1 \
      || { say "STOP: $arm training failed: $(tail -2 "$RUN/train_$arm.log" | tr '\n' ' ')"; exit 6; }
    [ -f "$RUN/$arm/DONE" ] || { say "STOP: $arm ended without the DONE marker, see $RUN/train_$arm.log"; exit 6; }
  fi
  if [ ! -f "$RUN/$arm/scores.json" ]; then
    "$PY" -m ln.train score "${COMMON[@]}" "${HOST[@]}" --out "$RUN/$arm" --dump-hold >> "$RUN/train_$arm.log" 2>&1 \
      || { say "STOP: $arm scoring failed: $(tail -2 "$RUN/train_$arm.log" | tr '\n' ' ')"; exit 6; }
  fi
  say "$arm: $(tr -d '\n' < "$RUN/$arm/scores.json") (twin t1: val_fresh 0.39399 / k4 0.39334 / k7 0.39262 / hold 0.31285)"
  pack
done
say "CF ALL DONE ($ARMS)"
