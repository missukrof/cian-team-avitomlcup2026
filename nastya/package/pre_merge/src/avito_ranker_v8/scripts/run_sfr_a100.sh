#!/usr/bin/env bash
set -uo pipefail
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
H=$(dirname "$CODE")
V=$H/avito-ranker-v2
PY=$V/.venv/bin/python
export V2_HOME=$V V2_DATA=$H/files/competition V2_STORE=$V/store V2_ART=$CODE/artifacts
export PYTHONPATH=$CODE:$H/avito-ranker-v7 PYTHONSAFEPATH=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKERS=${WORKERS:-4}; START_GB=${START_GB:-24}; WIDE=${WIDE:-1}; MIN_FREE_GB=${MIN_FREE_GB:-20}
say() { echo "[$(date '+%F %T')] $*"; }
avail() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
free_gb() { df -Pk "$H" | awk 'NR==2 {print int($4 / 1048576)}'; }
mkdir -p "$CODE/logs" "$CODE/artifacts"
DEC=$CODE/logs/sfr_decisions.txt
decide() { echo "[$(date '+%F %T')] $*" | tee -a "$DEC"; }
FILTER="UserWarning\|warnings.warn\|tensor.detach\|fork()\|deadlock\|multiprocessing module\|fixed in Python 3.14\|pola.rs\|self.pid = os.fork\|^\s*$"
TRAIN=()
for a in $(seq 0 32 480); do TRAIN+=(--train "train_${a}_$((a + 32))"); done
COMMON=(--amp bf16 --workers "$WORKERS" --proc_workers --ema 0.999 --lr 5e-4 --warmup 2000 --budget 22000 --cycles 3
        --pos_dropout 0.3 --ckpt_every 2000 --eval_every 20000 --gate 0.376 --score_test --resume)
declare -A ARM=(
  [s0]="--seed 0 --aux_form pl --aux 0.5"
  [s1]="--seed 0 --aux_form pair --aux 15"
  [s2]="--seed 0 --aux_form pair --aux 15 --metrics 4 --nearest 8 --metric_bias"
)

check_code() {
  "$PY" -c "import avito_ranker_v8.train as t, avito_ranker_v7.train as t7, avito_ranker_v2.common as c; \
assert t.__file__.startswith('$CODE/'), t.__file__; assert str(c.STORE) == '$V/store' and str(c.ART) == '$CODE/artifacts', (c.STORE, c.ART)" \
    || { say "the code imported is not the bundle's (PYTHONPATH / V2_* paths)"; exit 1; }
}

step_setup() {
  [ -x "$PY" ] && "$PY" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null && { say "setup: environment present, CUDA ok"; return 0; }
  ( cd "$V" && bash scripts/setup_env.sh ) || { say "setup failed"; exit 1; }
  "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1
  ( cd "$CODE" && "$PY" -m pytest -q tests ) || { say "unit tests failed on the server"; exit 1; }
}

step_data() {
  local F=$H/files
  mkdir -p "$F"; cd "$F" || exit 1
  if [ -f .data_ok ]; then say "data: verified earlier"; return 0; fi
  [ "$(free_gb)" -ge 60 ] || { say "data: need >= 60 GB free (zip 19 GB + unpacked), have $(free_gb)"; exit 1; }
  if command -v aria2c > /dev/null; then
    aria2c -x 16 -s 16 -k 64M -c --file-allocation=none --auto-file-renaming=false -o competition.zip \
      https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip || exit 1
  else
    curl -L -C - --retry 5 --retry-delay 5 -o competition.zip https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip || exit 1
  fi
  curl -L -C - --retry 5 --retry-delay 5 -o sample_submission.parquet https://storage.yandexcloud.net/avitotech-mlcup-2026/sample_submission.parquet || exit 1
  unzip -q -o competition.zip || "$PY" -m zipfile -e competition.zip . || exit 1
  sha256sum -c --quiet "$CODE/files_manifest.sha256" || { say "data: sha256 mismatch against files_manifest.sha256 - stop"; exit 1; }
  touch .data_ok && rm -f competition.zip
  say "data OK ($(du -sh "$F" | cut -f1))"
}

step_stores() {
  local CLI=$V/.venv/bin/avito-ranker-v2
  cd "$V" || exit 1
  "$CLI" check --need-cuda || exit 1
  [ -f store/val/.done ] || "$CLI" build-store val --global-emb || exit 1
  [ -f store/test/.done ] || "$CLI" build-store test --global-emb || exit 1
  local jobs=$(( $(avail) / 6 )); [ "$jobs" -lt 1 ] && jobs=1; [ "$jobs" -gt 8 ] && jobs=8
  "$CLI" build-train --chunk 32 --nfiles 512 --jobs "$jobs" --global-emb 2>&1 | tee "$CODE/logs/stores.log" || exit 1
  for a in $(seq 0 32 480); do [ -f "store/train_${a}_$((a + 32))/.done" ] || { say "store train_${a}_$((a + 32)) missing"; exit 1; }; done
  say "stores ready: $(du -sh store | cut -f1); warming the page cache (embedding tables)"
  cat "$V2_DATA"/{train,val,test}/item_embeddings/data.memmap > /dev/null
}

step_smoke() {
  check_code
  cd "$CODE" || exit 1
  local S=(--train train_0_32 --tag smoke --amp bf16 --workers "$WORKERS" --proc_workers --budget 22000 --cycles 1 --max_steps 300
           --warmup 50 --ckpt_every 100 --eval_every 100000 --aux_form pair --aux 15 --metrics 4 --nearest 8 --metric_bias --score_test)
  rm -f artifacts/*smoke*
  "$PY" -m avito_ranker_v8.train "${S[@]}" --stop_at 200 2>&1 | grep -v "$FILTER" | tee logs/train_smoke.log
  "$PY" -m avito_ranker_v8.train "${S[@]}" --resume 2>&1 | grep -v "$FILTER" | tee -a logs/train_smoke.log
  [ -f artifacts/result_smoke.json ] && [ -f artifacts/v8_smoke_c1_test.parquet ] || { say "SMOKE FAILED (logs/train_smoke.log)"; exit 1; }
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv
  say "smoke OK: $(grep 'steps/s' logs/train_smoke.log | tail -1 | grep -o '[0-9.]* steps/s'); full arm ≈ 3 x 3.15 M feeds / (feeds per step x steps/s)"
}

wait_ram() {
  local ok=0 told=0
  while :; do
    if [ "$(avail)" -ge "$START_GB" ] && [ "$(free_gb)" -ge "$MIN_FREE_GB" ]; then ok=$((ok + 1)); else ok=0; fi
    [ "$ok" -ge 3 ] && return 0
    [ "$told" = 0 ] && { say "$1: waits for >= ${START_GB} GB available RAM (now $(avail) GB) and >= ${MIN_FREE_GB} GB disk"; told=1; }
    sleep 60
  done
}

run_arm() {   # run_arm TAG FLAGS... : resumable; writes logs/train_TAG.log
  local tag=$1; shift
  if [ -f "$CODE/artifacts/result_$tag.json" ]; then say "$tag: finished earlier"; return 0; fi
  [ -f "$CODE/artifacts/ckpt_$tag.pt" ] || wait_ram "$tag"
  say "$tag: start ($*; available RAM $(avail) GB)"
  ( cd "$CODE" && "$PY" -m avito_ranker_v8.train "${TRAIN[@]}" --tag "$tag" "${COMMON[@]}" "$@" 2>&1 | grep -v --line-buffered "$FILTER" >> "logs/train_$tag.log" )
  [ -f "$CODE/artifacts/result_$tag.json" ] || { decide "$tag: FAILED or stopped - $(tail -1 "$CODE/logs/train_$tag.log" | cut -c1-200)"; return 1; }
}

rules() {   # prints the rules of the header on the finished result files; writes logs/sfr_choice.txt (the chosen arm)
  "$PY" - "$CODE/artifacts" "$CODE/logs/sfr_choice.txt" <<'PYEOF' | tee -a "$DEC"
import json, os, sys
art, out = sys.argv[1], sys.argv[2]
def res(t):
    p = os.path.join(art, f"result_{t}.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    return None if "stopped_by_gate" in r else r
R = {t: res(t) for t in ("s0", "s1", "s2", "s3", "s4")}
for t, r in R.items():
    if r:
        cyc = {k: v["ema"].get("mean") for k, v in sorted(r["cycles"].items())}
        print(f"   {t}: " + ", ".join(f"{k} {v}" for k, v in cyc.items()) + f"; g to key {r['cycles'][max(r['cycles'])]['ema'].get('g')}")
m = {t: r["mean"] for t, r in R.items() if r and r.get("mean") is not None}
choice = "s0" if "s0" in m else None
if "s0" in m and "s1" in m:
    d = m["s1"] - m["s0"]; ok = d >= 0.0010
    print(f"   RULE R1 (order head): s1 - s0 = {d:+.5f} -> {'PAIRWISE head adopted' if ok else 'base head stays'}")
    if ok:
        choice = "s1"
if "s1" in m and "s2" in m:
    d = m["s2"] - m["s1"]
    print(f"   RULE R2 (geometry): s2 - s1 = {d:+.5f} -> {'metrics + nearest adopted' if d >= 0.0010 else 'not adopted'}")
if choice and "s2" in m and m["s2"] >= m[choice] + 0.0010:
    choice = "s2"
if choice is None and m:
    choice = max(m, key=m.get)
print(f"   RULE B: chosen arm {choice} ({m.get(choice)})")
if "s3" in m and "s4" in m and choice in m:
    d1, d2 = m["s4"] - m["s3"], m["s4"] - m[choice]
    print(f"   RULE W: s4 - s3 = {d1:+.5f}, s4 - {choice} = {d2:+.5f} -> {'d 384 / 6 layers adopted' if min(d1, d2) >= 0.0010 else 'd 256 / 4 layers stays'}")
if choice:
    open(out, "w").write(choice + "\n")
PYEOF
}

step_train() {
  check_code
  say "phase 1: arms s0 s1 s2 in parallel (available RAM $(avail) GB, free disk $(free_gb) GB, GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader))"
  local pids=()
  for t in s0 s1 s2; do
    run_arm "$t" ${ARM[$t]} &
    pids+=($!); sleep 180                       # the next arm asks for RAM after this one has loaded its stores
  done
  for p in "${pids[@]}"; do wait "$p"; done
  decide "phase 1 done"; rules
  local ch; ch=$(cat "$CODE/logs/sfr_choice.txt" 2>/dev/null)
  [ -n "$ch" ] || { decide "no finished arm in phase 1 - phase 2 not started"; return 1; }
  decide "phase 2 from arm $ch: s3 (seed 1)$([ "$WIDE" = 1 ] && echo ', s4 (d 384, 6 layers)')"
  local base=${ARM[$ch]/--seed 0/}
  pids=()
  run_arm s3 --seed 1 $base & pids+=($!)
  if [ "$WIDE" = 1 ]; then
    sleep 180
    run_arm s4 --seed 0 --d 384 --layers 6 $base & pids+=($!)
  fi
  for p in "${pids[@]}"; do wait "$p"; done
  decide "phase 2 done"; rules
}

step_pack() {
  cd "$CODE" || exit 1
  local OUT=$H/results_sfr.zip FILES=()
  for f in artifacts/v8_s[0-9]_c[23]_val.parquet artifacts/v8_s[0-9]_c[23]_test.parquet artifacts/result_s[0-9].json \
           artifacts/model_s[0-9]_c3.pt logs/train_s[0-9].log logs/train_smoke.log logs/sfr_decisions.txt logs/sfr_choice.txt; do
    [ -f "$f" ] && FILES+=("$f")
  done
  [ "${#FILES[@]}" -gt 0 ] || { say "pack: nothing to pack"; exit 1; }
  sha256sum "${FILES[@]}" > logs/results_sfr.sha256
  rm -f "$OUT"
  if command -v zip > /dev/null; then zip -q "$OUT" "${FILES[@]}" logs/results_sfr.sha256; else "$PY" -m zipfile -c "$OUT" "${FILES[@]}" logs/results_sfr.sha256; fi
  say "RESULTS: $OUT ($(du -h "$OUT" | cut -f1)); sha256 $(sha256sum "$OUT" | cut -d' ' -f1)"
}

case "${1:-}" in
  setup) step_setup ;;
  data) step_data ;;
  stores) step_stores ;;
  smoke) step_smoke ;;
  train) step_train ;;
  rules) rules ;;
  pack) step_pack ;;
  all) step_setup && step_data && step_stores && step_smoke && step_train; step_pack ;;
  *) sed -n '2,40p' "$0"; exit 1 ;;
esac
