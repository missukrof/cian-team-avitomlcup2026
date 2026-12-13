#!/bin/bash
set -u
cd nastya/package/pre_merge/main_branch/hack/avito-ranker || exit 1
LOG=artifacts/audit_2026-11-12_covis_full
PY=.venv/bin/python
say() { echo "[$(date '+%F %T')] $*" | tee -a "${LOG}_queue.log"; }

free_enough() {
  local heavy disk mem
  heavy=$(ps -axo pid,pcpu,args | awk '$2 >= 60 && /[p]ython/ && !/make_covis_full|covis_full_window_probe|test_covis/ {print $1}' | head -n 1)
  disk=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
  mem=$(memory_pressure 2> /dev/null | awk -F': ' '/System-wide memory free percentage/ {print int($2)}')
  WHY="heavy python pid ${heavy:-none}, free disk ${disk} GB, free memory ${mem:-?}%"
  [ -z "$heavy" ] && [ "$disk" -ge 2 ] && [ "${mem:-0}" -ge 25 ]
}

wait_free() {
  local ok=0 n=0
  while [ "$ok" -lt 3 ]; do
    if free_enough; then ok=$((ok + 1)); else ok=0; [ $((n % 15)) -eq 0 ] && say "waiting for a free machine before «$1»: $WHY"; fi
    n=$((n + 1))
    [ "$n" -gt 720 ] && { say "gave up waiting before «$1» (12 h): $WHY"; exit 2; }
    [ "$ok" -lt 3 ] && sleep 60
  done
  say "machine free ($WHY) -> $1"
}

step() {
  local name=$1 log=$2; shift 2
  wait_free "$name"
  if nice -n 10 "$@" > "$log" 2>&1; then say "$name: done ($(tail -n 1 "$log" | cut -c1-160))"
  else say "$name: FAILED (exit $?), see $log: $(tail -n 2 "$log" | tr '\n' ' ' | cut -c1-300)"; exit 1; fi
}

say "stage CVF queued (pid $$)"
step "tests" "${LOG}_tests.log" $PY -m pytest tests/test_covis_full.py tests/test_covis.py -q -p no:cacheprovider
step "val features" "${LOG}_val.log" $PY -I -u ../solution/probes/make_covis_full.py val 24
step "probe" "${LOG}_probe.log" $PY -I -u ../solution/probes/covis_full_window_probe.py
say "$(grep -E '^VERDICT' "${LOG}_probe.log" || echo 'no verdict line in the probe log')"
if grep -qE '^VERDICT: ADOPT' "${LOG}_probe.log"; then
  step "test features" "${LOG}_test.log" $PY -I -u ../solution/probes/make_covis_full.py test 48
  say "ADOPT: val and test features are ready; next (by hand, with the user): builder copy for a candidate file, Private-regime probe"
else
  say "not adopted: the test features are not built"
fi
rm -f artifacts/knn_quality/covis_full_val_smoke.parquet
say "stage CVF chain finished"
