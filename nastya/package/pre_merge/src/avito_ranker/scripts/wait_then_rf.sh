#!/bin/bash
cd work/avito-ranker || exit 1
say() { echo "[$(date '+%F %T')] $*" >> logs/rf_wait.log; }
say "waiting (pid $$)"
t0=$(date +%s); n=0
while :; do
  busy=""
  pgrep -f "wait_then_t[5]" > /dev/null && busy="$busy T5-waiter"
  pgrep -f "run_uni_t[5]" > /dev/null && busy="$busy T5"
  pgrep -f "run_x[78]_l4" > /dev/null && busy="$busy X7/X8"
  pgrep -f "avito_ranker_v[257]\.(train|finetune)" > /dev/null && busy="$busy v2/v5/v7-train"
  pgrep -f "avito-ranker --config" > /dev/null && busy="$busy trainer"
  g=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null | grep -c .)
  [ "$g" -gt 0 ] && busy="$busy gpu:$g"
  free_gb=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
  [ "$free_gb" -lt 4 ] && busy="$busy disk:${free_gb}GB"
  if [ -z "$busy" ]; then n=$((n + 1)); else n=0; fi
  [ "$n" -ge 2 ] && break
  [ $(( ($(date +%s) - t0) / 3600 )) -ge 60 ] && { say "60 h without a free L4 (last: $busy) - stage RF NOT started"; exit 1; }
  [ $(( ($(date +%s) - t0) / 300 % 12 )) -eq 0 ] && say "busy:$busy"
  sleep 300
done
say "the L4 is free twice 5 min apart ($free_gb GB disk) - stage RF starts"
scripts/gpu_l4_rf.sh > logs/t4_RF.log 2>&1
rc=$?
say "stage RF exited with $rc"
[ -s logs/rf_done.txt ] || echo "$(date '+%F %T') 0 STAGE-EXIT-$rc: $(tail -n 1 logs/t4_RF.log | cut -c1-200)" > logs/rf_done.txt
