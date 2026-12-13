#!/usr/bin/env bash
set -uo pipefail
H=${E8_HOME:-${WORK_ROOT:-.}/hack}; G=$H/e8_2026-11-23
REPO_PKG=${REPO_PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}
if [ ! -d "$G/avito-ranker-v8" ]; then
  mkdir -p "$G/avito-ranker-v8" && grep -v '^#' "$REPO_PKG/pre_merge/variants/e8/avito_ranker_v8_e8_files.txt" | while read -r f; do
    [ -f "$REPO_PKG/pre_merge/src/avito_ranker_v8/$f" ] && install -D "$REPO_PKG/pre_merge/src/avito_ranker_v8/$f" "$G/avito-ranker-v8/$f"; done
  patch -s -p1 -d "$G" < "$REPO_PKG/pre_merge/variants/e8/avito_ranker_v8_e8.patch" || exit 1
fi
cd "$G" || exit 1
. "${E8_ENV:-$H/e4age_2026-11-20/env.sh}"
export V2_ART=$G/artifacts PYTHONPATH=$G/avito-ranker-v8${PYTHONPATH:+:$PYTHONPATH}
mkdir -p logs "$V2_ART"
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
LOG=$G/logs/e8_driver.log
say() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG" >> "$H/e8_day.log"; }
runner=$G/avito-ranker-v8/scripts/run_e4.sh
ARMS=(${E8_ARMS:-e8:80})
BUDGETS=(${E8_BUDGETS:-90000 70000})
PAR=${E8_PAR:-1}
mem_used_gib() { local f; for f in /sys/fs/cgroup/memory/memory.usage_in_bytes /sys/fs/cgroup/memory.current; do
  [ -r "$f" ] && { awk '{printf "%d", $1 / 2^30}' "$f"; return; }; done; echo 0; }
mem_limit_gib() { local f; for f in /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/memory.max; do
  [ -r "$f" ] && { awk '{ if ($1 == "max") print 9999; else printf "%d", $1 / 2^30 }' "$f"; return; }; done; echo 9999; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1 | tr -dc 0-9 || echo 0; }
mine_running() { local n=0 p; for p in "${!pid[@]}"; do kill -0 "${pid[$p]}" 2>/dev/null && n=$((n + 1)); done; echo $n; }
gate() {
  while :; do
    local all mine; all=$(pgrep -f "avito_ranker_v8.train" | wc -l); mine=$(mine_running)
    if [ "$mine" -lt "$PAR" ] && [ $((all - mine)) -le "${E8_MAX_OTHERS:-2}" ] \
       && [ "$(mem_used_gib)" -lt $(( $(mem_limit_gib) - 27 )) ] \
       && [ "$(df -Pm "$H" | awk 'NR==2{print $4}')" -ge "${E8_MIN_FREE_MB:-8000}" ] \
       && [ "$(gpu_free_mb)" -ge "${E8_MIN_GPU_MB:-40000}" ]; then return; fi
    sleep 120
  done
}
for x in "${ARMS[@]}"; do case ${x%%:*} in e8) ;; *) say "E8 FAILED: unknown arm $x"; exit 2 ;; esac; done
{ [ -f "$V2_STORE/.crosspop_done" ] && [ -f "$V2_STORE/.agepop_done" ]; } || { say "E8 FAILED: no POP6 / age caches in $V2_STORE"; exit 2; }
"$PYTHON" -m pytest -q -p no:cacheprovider avito-ranker-v8/tests/test_e8.py avito-ranker-v8/tests/test_s9.py avito-ranker-v8/tests/test_e5.py avito-ranker-v8/tests/test_e7v2.py \
  > logs/e8_tests.log 2>&1 || { say "E8 FAILED: tests, see $G/logs/e8_tests.log"; exit 3; }
say "E8 tests: $(tail -1 logs/e8_tests.log); arms ${ARMS[*]}; parallel $PAR"

declare -A pid
for x in "${ARMS[@]}"; do
  arm=${x%%:*}; seed=${x##*:}; tag=${arm}_s${seed}
  budget=""
  try_budgets=("${BUDGETS[@]}")
  [ -s "logs/budget_$tag" ] && try_budgets=("$(cat "logs/budget_$tag")")
  for b in "${try_budgets[@]}"; do
    for try in $(seq 3); do
      gate
      E8_BUDGET=$b V2_ART=$V2_ART/smoke_$tag WORKERS=4 E4_TRAIN_STORES=train_0_32 bash "$runner" "$arm" "$seed" --cycles 1 --max_steps 32 \
        --warmup 5 --ckpt_every 20 --stop_at 20 --tag "smoke_$tag" > "logs/smoke_${tag}_$b.log" 2>&1
      rm -rf "$V2_ART/smoke_$tag"
      grep -q "stopped at step 20" "logs/smoke_${tag}_$b.log" && { budget=$b; break 2; }
      grep -qi "out of memory" "logs/smoke_${tag}_$b.log" || { say "E8 $tag FAILED: smoke at $b (not OOM), see $G/logs/smoke_${tag}_$b.log"; continue 3; }
      [ $(( $(pgrep -f "avito_ranker_v8.train" | wc -l) )) -eq 0 ] && break
      say "E8 $tag: smoke at $b out of memory next to other trainers - retry in 20 min ($try / 3)"; sleep ${E8_SLEEP:-1200}
    done
    say "E8 $tag: budget $b does not fit"
  done
  [ -n "$budget" ] || { say "E8 $tag FAILED: no budget of ${try_budgets[*]} fits"; continue; }
  grep -q "S9 modules" "logs/smoke_${tag}_$budget.log" || { say "E8 $tag FAILED: smoke log does not show the S9 modules"; continue; }
  [ "$budget" = 90000 ] || say "E8 WARNING: $tag trains at budget $budget instead of 90 000 (record in the register)"
  echo "$budget" > "logs/budget_$tag"
  gate
  E8_BUDGET=$budget WORKERS=6 bash "$runner" "$arm" "$seed" >> "logs/train_$tag.log" 2>&1 &
  pid[$tag]=$!; say "E8 TRAIN $tag pid ${pid[$tag]} (budget $budget)"; sleep ${E8_SLEEP:-600}
done
ok=()
for tag in "${!pid[@]}"; do
  if wait "${pid[$tag]}" && grep -q FINAL "logs/train_$tag.log"; then ok+=("$tag"); say "E8 DONE $tag: $(grep -h FINAL "logs/train_$tag.log" | tail -1 | cut -c1-200)"
  else say "E8 $tag FAILED, see $G/logs/train_$tag.log"; fi
done
[ ${#ok[@]} -gt 0 ] || { say "E8 FAILED: no arm finished"; exit 6; }
cd "$V2_ART"
files=$(for t in "${ok[@]}"; do ls e5*_"$t"_*.parquet "model_$t.pt" "result_$t.json" 2>/dev/null; done)
sha256sum $files > SHA256SUMS_e8
tar -cf "$G/results_e8.tar" $files SHA256SUMS_e8 -C "$G" logs
say "E8 ALL DONE (${ok[*]}): results_e8.tar $(sha256sum "$G/results_e8.tar" | cut -c1-16) - judge on the laptop: solution/probes/s11/zf6_probe.py"
