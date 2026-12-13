#!/usr/bin/env bash
{
cd "$(dirname "$0")/.." || exit 1
ts() { date '+%F %T'; }
LOG=logs/s1_linear_reg.log; ZIP=../avito-ranker-code.zip
D96=(--config configs/v1_full_neg40.yaml nn-train --label NN_BNEG40_ep4d96 --seed 1 --history --epochs 4 --pos-mode tower --pos-dropout 0.3
     --aux-weight 0.5 --d 96)
[ -f "$ZIP" ] || { echo "no $ZIP: place avito-ranker-code.zip in parent dir first"; exit 1; }
[ -f "$LOG" ] || { echo "no $LOG"; exit 1; }

echo "[$(ts)] waiting for seed 0 of gpu_s1_linear_reg.sh (packed results_s1_reg_s0)"
until grep -q "packed results_s1_reg_s0" "$LOG"; do
  pgrep -f gpu_s1_linear_reg.sh >/dev/null || { echo "[$(ts)] gpu_s1_linear_reg.sh is not running and seed 0 was not packed"; break; }
  sleep 30
done
pkill -f "logs/s1_linear_reg.pid" && echo "[$(ts)] removed a wait-loop queued behind gpu_s1_linear_reg.sh"
run_d96=1
if grep -q ">>> reg_d96_s1" "$LOG"; then
  echo "[$(ts)] d96 seed 1 already started inside gpu_s1_linear_reg.sh: letting the script finish"
  while pgrep -f gpu_s1_linear_reg.sh >/dev/null; do sleep 30; done
  run_d96=0
else
  pkill -f gpu_s1_linear_reg.sh && echo "[$(ts)] stopped gpu_s1_linear_reg.sh (and its memory watcher)"
  sleep 3
  pkill -f "avito-ranker --config .* nn-train" && echo "[$(ts)] stopped its seed-1 step: $(grep '>>> reg_' "$LOG" | tail -1 | cut -c1-60)"
fi
for _ in $(seq 60); do pgrep -f "avito-ranker --config" >/dev/null || break; sleep 5; done
if pgrep -f "avito-ranker --config" >/dev/null; then
  echo "[$(ts)] avito-ranker still running (pid $(pgrep -f 'avito-ranker --config' | tr '\n' ' ')): stopping"; exit 1
fi
if command -v flock >/dev/null 2>&1; then
  for _ in $(seq 24); do flock -n logs/.gpu.lock true && break; sleep 5; done
  flock -n logs/.gpu.lock true || { echo "[$(ts)] logs/.gpu.lock still held (pgrep -fa 'avito-ranker|gpu_'): stopping"; exit 1; }
fi
echo "[$(ts)] GPU free"

unzip -oq "$ZIP" -x scripts/gpu_reg_cut_distill.sh -d . || { echo "unzip $ZIP failed"; exit 1; }
grep -q '"relevance"' avito_ranker/nn/distill.py || { echo "$ZIP has old code (no relevance target)"; exit 1; }
echo "[$(ts)] code updated from $ZIP"

line=$(grep "^\[NN_BNEG40_ep4d96/b_hist_tower_pd0.3_aux0.5_s0\] val-B" "$LOG" | tail -1)
if [ "$run_d96" = 1 ] && [ -n "$line" ]; then
  verdict=$(echo "$line" | awk '{m = ($3 + $7) / 2; printf "%s %.5f", (m >= 0.383375 ? "run" : "skip"), m}')
  echo "[$(ts)] $line"
  echo "[$(ts)] d96 s0: mean of val-B and val-A-ft ${verdict#* } (base S1-linear s0 0.38388, seed 1 runs at >= 0.38338) -> ${verdict%% *} d96 s1"
  if [ "${verdict%% *}" = run ]; then
    ( source scripts/_common.sh; step reg_d96_s1 $AR "${D96[@]}" ) \
      && scripts/pack_results.sh s1_reg_s1 NN_BNEG40_ep4d96_b_hist_tower_pd0.3_aux0.5_s1
  fi
elif [ "$run_d96" = 1 ]; then
  echo "[$(ts)] no d96 s0 result in $LOG: d96 s1 not run"
fi

scripts/gpu_s1_distill.sh
echo "[$(ts)] reg cut + distillation chain done"
exit
}
