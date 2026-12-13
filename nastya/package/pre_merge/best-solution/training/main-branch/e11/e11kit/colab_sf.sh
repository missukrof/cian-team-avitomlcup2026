#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
DRIVE_DIR=${DRIVE_DIR:-${DRIVE_ROOT:-drive}/avito_s10_v2}
LOCAL=${LOCAL:-${COLAB_ROOT:-.}/s10work}
ARMS=${SF_ARMS:-sf398:90}
MODE=${SF_MODE:-train}
[ "$MODE" = teacher ] && ARMS=teacher_${SF_TEACHER_ORDER:-asc}
RUN=$DRIVE_DIR/run_sf_${ARMS//[: ]/_}
mkdir -p "$LOCAL" "$RUN"
LOG=$RUN/colab_sf.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

gpu=$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1)
mem=$(echo "$gpu" | awk -F', ' '{print $2}'); cc=$(echo "$gpu" | awk -F', ' '{print $3}')
say "GPU: $gpu; RAM $(free -g | awk '/Mem/{print $2}') GB; CPUs $(nproc); disk $(df -Pm "$LOCAL" | awk 'NR==2{print $4}') MB free"
[ "${mem:-0}" -ge 39000 ] || { say "STOP: SF-398 needs a GPU with >= 40 GB (better 80 GB); this one has ${mem} MiB"; exit 2; }
accums=${SF_ACCUMS:-1 2 3}
[ "$mem" -ge 79000 ] || { accums=${SF_ACCUMS:-2 3 4}; say "WARNING: ${mem} MiB card - accumulation starts at 2, the run is ~1.5x slower"; }

PY=$LOCAL/venv/bin/python
if [ "${cc%%.*}" -ge 10 ]; then torch_pin=2.7.1; index=https://download.pytorch.org/whl/cu128
else torch_pin=2.6.0; index=https://download.pytorch.org/whl/cu124; fi
cuda_ok() { "$PY" -c "import torch; x = torch.ones(64, 64, device='cuda'); assert float((x @ x).sum()) == 64 ** 3" > /dev/null 2>&1; }
if [ ! -x "$PY" ]; then
  pip -q install uv
  uv venv -q --python 3.12 "$LOCAL/venv"
fi
if ! cuda_ok; then
  say "venv: installing torch $torch_pin ($index) for compute capability $cc"
  command -v uv > /dev/null || pip -q install uv
  uv pip install -q --python "$PY" "torch==$torch_pin" --index-url "$index"
  uv pip install -q --python "$PY" numpy==1.26.4 polars==1.14.0 click pytest
  cuda_ok || { say "STOP: torch in $LOCAL/venv cannot run a CUDA kernel on this card ($gpu)"; exit 2; }
fi
"$PY" -c "import torch, numpy, polars; print('torch', torch.__version__, torch.cuda.get_device_name(), 'numpy', numpy.__version__, 'polars', polars.__version__)" | tee -a "$LOG"

DATA=$LOCAL/competition
if [ ! -f "$DATA/.ok" ]; then
  if [ -f "$DRIVE_DIR/competition.tar" ]; then say "raw data: extracting competition.tar"; tar -xf "$DRIVE_DIR/competition.tar" -C "$LOCAL"
  elif [ -d "$DRIVE_DIR/competition" ]; then say "raw data: copying the competition folder"; cp -r "$DRIVE_DIR/competition" "$LOCAL/"
  else say "STOP: no $DRIVE_DIR/competition(.tar)"; exit 2; fi
  n=$(ls "$DATA"/train/impressions/*.parquet | wc -l)
  [ "$n" -eq 512 ] || { say "STOP: $n train impression files (need 512)"; exit 2; }
  for s in train val test; do [ -s "$DATA/$s/item_embeddings/data.memmap" ] || { say "STOP: no embeddings of $s"; exit 2; }; done
  touch "$DATA/.ok"
fi
say "raw data: $(du -sh "$DATA" | cut -f1)"

[ -d "$RUN/sf_2026-11-24" ] || cp -r "$KIT/sf_2026-11-24" "$RUN/"
cat > "$LOCAL/env_sf.sh" <<EOF
export V2_DATA=$DATA V2_STORE=$LOCAL/store V2_ART=$LOCAL/prep_art PYTHON=$PY
REPO_PKG=${REPO_PKG:-$(cd "$KIT/../../../../../.." && pwd)}   # nastya/package of the repository (code trees in pre_merge/src)
[ -d "$RUN/sf_2026-11-24/avito-ranker-v8" ] || cp -r "$REPO_PKG/pre_merge/src/avito_ranker_v8" "$RUN/sf_2026-11-24/avito-ranker-v8"
export PYTHONPATH=$RUN/sf_2026-11-24/avito-ranker-v8:$REPO_PKG/pre_merge/src/avito_ranker_v7:$REPO_PKG/pre_merge/src/avito_ranker_v2
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export E11_DOM=e11 E11_OW=e11 E11_HOLD=e11
EOF
. "$LOCAL/env_sf.sh"
say "stage-0 flags: $(grep -v '^#' "$RUN/sf_2026-11-24/sf_stage0.env" 2>/dev/null | tr '\n' ' ')"

if [ ! -f "$V2_STORE/.agepop_done" ]; then
  if [ -f "$DRIVE_DIR/s10_store.tar" ]; then say "store: extracting s10_store.tar"; tar -xf "$DRIVE_DIR/s10_store.tar" -C "$LOCAL"
  else
    mkdir -p "$V2_STORE" "$V2_ART" "$RUN/prep_logs"
    say "store: build (stores -> crosspop -> agepop), ~1-1.5 h"
    "$PY" -m avito_ranker_v2.cli build-train --jobs 8 --global-emb > "$RUN/prep_logs/build_train.log" 2>&1
    "$PY" -m avito_ranker_v2.cli build-store val --global-emb >> "$RUN/prep_logs/build_eval.log" 2>&1
    "$PY" -m avito_ranker_v2.cli build-store test --global-emb >> "$RUN/prep_logs/build_eval.log" 2>&1
    say "stores: $(ls -d "$V2_STORE"/train_* | wc -l) train stores"
    "$PY" -m avito_ranker_v8.crosspop > "$RUN/prep_logs/crosspop.log" 2>&1
    sha256sum "$V2_STORE/val/crosspop.npy" | grep -q d817efb348eae115971fef7f7c7d9beaee05790de6057101ad45efab6e18c1ab \
      || { say "STOP: val crosspop.npy differs from the 19 Nov reference (d817efb3...) - wrong raw data"; exit 3; }
    say "crosspop ok (val sha = reference)"
    "$PY" -m avito_ranker_v8.agepop --ages 2 4 6 8 10 --ks 0 4 7 > "$RUN/prep_logs/agepop.log" 2>&1
    grep -E "sanity|empty shown" "$RUN/prep_logs/agepop.log" | tee -a "$LOG" || true
    [ -f "$V2_STORE/.agepop_done" ] || { say "STOP: agepop did not finish, see prep_logs/agepop.log"; exit 3; }
  fi
fi
[ -f "$V2_STORE/.crosspop_done" ] && [ -f "$V2_STORE/.agepop_done" ] || { say "STOP: store incomplete"; exit 3; }
say "store ok: $(du -sh "$V2_STORE" | cut -f1)"

if [ -n "${SF_OW:-}" ]; then
  [ -s "$KIT/i568/train_order_w.parquet" ] || { say "STOP: SF_OW=$SF_OW but the kit has no i568/train_order_w.parquet"; exit 2; }
  "$PY" -m avito_ranker_v8.order_weights "$SF_OW" "$KIT/i568/train_order_w.parquet" > "$RUN/order_weights.log" 2>&1 \
    || { say "STOP: order weights failed, see $RUN/order_weights.log"; exit 3; }
  say "order weights $SF_OW: $(tail -1 "$RUN/order_weights.log")"
fi

TEACHER=${KD_TEACHER:-new4}
if [ "$MODE" = teacher ] || [[ " $ARMS " == *" kdstu:"* ]]; then
  CACHE=$DRIVE_DIR/teacher_cache_$TEACHER; mkdir -p "$CACHE"
  order=$(seq 0 32 480); [ "${SF_TEACHER_ORDER:-asc}" = desc ] && order=$(seq 480 -32 0)
  for t in $order; do
    st=train_${t}_$((t + 32))
    if [ ! -s "$V2_STORE/$st/teacher_$TEACHER.npy" ] && [ -s "$CACHE/$st.npy" ] && [ -s "$CACHE/$st.json" ]; then
      cp "$CACHE/$st.npy" "$V2_STORE/$st/teacher_$TEACHER.npy"; cp "$CACHE/$st.json" "$V2_STORE/$st/teacher_$TEACHER.json"
    fi
    if [ ! -s "$V2_STORE/$st/teacher_$TEACHER.npy" ]; then
      say "teacher $TEACHER: building $st"
      V2_ART=$KIT/i568/ckpt "$PY" -m avito_ranker_v8.ens_teacher "$TEACHER" --member e7v3_s29:e5 --member e7v3_s29:e5j \
        --member s9_s60:e4 --member e7_dro_s52:e4 --train "$st" --workers 6 --budget 48000 --amp bf16 >> "$RUN/teacher.log" 2>&1 \
        || { say "STOP: teacher failed on $st, see $RUN/teacher.log"; exit 3; }
      cp "$V2_STORE/$st/teacher_$TEACHER.npy" "$CACHE/$st.npy.tmp"; mv "$CACHE/$st.npy.tmp" "$CACHE/$st.npy"
      cp "$V2_STORE/$st/teacher_$TEACHER.json" "$CACHE/$st.json"
      say "teacher $TEACHER: $st done ($(grep -c . "$CACHE/$st.json") json lines; $(grep -h 'KL(mix' "$RUN/teacher.log" | tail -1 | cut -c1-140))"
    fi
  done
  say "teacher $TEACHER: all 16 train stores ready (cache $CACHE)"
fi
if [ "$MODE" = teacher ]; then say "SF_MODE=teacher: done"; exit 0; fi

if [[ " $ARMS " == *" aa_"* || " $ARMS " == *" ah_"* ]]; then
  AA=${AA_ANCHOR:-e4oof}; need=0
  for t in $(seq 0 32 480); do [ -s "$V2_STORE/train_${t}_$((t + 32))/anchor_$AA.npy" ] || need=1; done
  if [ "$need" = 1 ]; then
    [ "$(ls "$DRIVE_DIR"/oof_e4half/e4_stats_calibrated_h*_s20_oof_train_*.parquet 2>/dev/null | wc -l)" -eq 32 ] \
      || { say "STOP: $DRIVE_DIR/oof_e4half/ must hold the 32 out-of-fold files of I447"; exit 2; }
    say "anchor $AA: building from $DRIVE_DIR/oof_e4half"
    "$PY" -m avito_ranker_v8.anchor "$AA" "$DRIVE_DIR/oof_e4half" > "$RUN/anchor.log" 2>&1 || { say "STOP: anchor failed, see $RUN/anchor.log"; exit 3; }
  fi
  say "anchor $AA: ready in all 16 train stores"
fi

if [[ " $ARMS " == *" e11:"* ]]; then
  [ -s "$KIT/i616/train_dom.parquet" ] || { say "STOP: the kit has no i616/train_dom.parquet"; exit 2; }
  if [ ! -f "$V2_STORE/domain_e11.json" ]; then
    "$PY" -m avito_ranker_v8.domain e11 "$KIT/i616/train_dom.parquet" --col pc --order_col p --order_name e11 \
      --holdout "${E11_HOLDOUT:-30000}" --hold_min 0.9 --hold_name e11 > "$RUN/e11_tables.log" 2>&1 \
      || { say "STOP: E11 tables failed, see $RUN/e11_tables.log"; exit 3; }
  fi
  fp=$(cd "$V2_STORE" && cat $(for t in $(seq 0 32 480); do echo "train_${t}_$((t + 32))/hold_e11.npy train_${t}_$((t + 32))/order_w_e11.npy train_${t}_$((t + 32))/dom_e11.npy"; done) | sha256sum | cut -c1-16)
  if [ -s "$RUN/e11_tables.fingerprint" ]; then
    [ "$(cat "$RUN/e11_tables.fingerprint")" = "$fp" ] || { say "STOP: E11 tables differ from the first session ($fp vs $(cat "$RUN/e11_tables.fingerprint"))"; exit 3; }
  else echo "$fp" > "$RUN/e11_tables.fingerprint"; fi
  mkdir -p "$RUN/sf_2026-11-24/logs"; cp "$V2_STORE/domain_e11.json" "$RUN/sf_2026-11-24/logs/"
  say "E11 tables ok (fingerprint $fp): $(tail -1 "$RUN/e11_tables.log" 2>/dev/null | cut -c1-160)"
fi

say "SF $ARMS: start / resume"
SF_HOME=$RUN SF_ENV=$LOCAL/env_sf.sh SF_ARMS="$ARMS" SF_ACCUMS="$accums" SF_OW="${SF_OW:-}" KD_TEACHER="$TEACHER" SF_PAR=${SF_PAR:-1} SF_MAX_OTHERS=0 SF_MIN_FREE_MB=1500 SF_MIN_GPU_MB=30000 \
  SF_SLEEP=60 bash "$RUN/sf_2026-11-24/run_sf.sh"
say "SF driver finished: $(tail -1 "$RUN/sf_2026-11-24/logs/sf_driver.log")"
if [ -s "$RUN/sf_2026-11-24/results_sf.tar" ] && [ -n "${SF_SLOT:-}" ] && [ -f "$DRIVE_DIR/$SF_SLOT" ]; then
  cat "$RUN/sf_2026-11-24/results_sf.tar" > "$DRIVE_DIR/$SF_SLOT"; say "result copied to the slot $SF_SLOT: $(sha256sum "$DRIVE_DIR/$SF_SLOT" | cut -c1-16)"
fi
ls -la "$RUN/sf_2026-11-24/results_sf.tar" 2>/dev/null | tee -a "$LOG"
