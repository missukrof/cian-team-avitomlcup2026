#!/bin/bash
# usage: seed_chain.sh SEED -- independent model from scratch: time-lagged item stats, 3 SGDR cycles, then recency
# fine-tuning on train days >= 11. Local only (no shared copies besides the final runs).
cd ~/avito_claude
S=$1; RUN=seed${S}_lag; L=logs/seed_chain.log
say() { echo "$(date +%T) seed $S $*" >> $L; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
PY=/opt/conda/bin/python
for i in 1 2 3 4; do
  [ -f runs/$RUN/DONE ] && break
  say "train try $i"
  $PY overnight.py --run $RUN --resume --cycles 3 --seed $S --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 >> logs/$RUN.log 2>&1
  say "train rc=$?"; sleep 20
done
[ -f runs/$RUN/DONE ] || { say FAILED; exit 1; }
for i in 1 2 3; do
  [ -f runs/${RUN}_rec/DONE ] && break
  $PY overnight.py --run ${RUN}_rec --init runs/$RUN/snapshots/c3/model.pt --cycles 1 --cycle-steps 6000 --peak 1e-4 --warmup 300 \
    --train-from-day 11 --eval-every 3000 --local-only --workers 4 --amp bf16 --seed $S --train-stats c_stats_lag.npy >> logs/${RUN}_rec.log 2>&1
  say "rec rc=$?"; sleep 20
done
mkdir -p ${SHARED:-$HOME/shared}/kirill/avito_night2/runs_h100 && cp -r runs/$RUN runs/${RUN}_rec ${SHARED:-$HOME/shared}/kirill/avito_night2/runs_h100/
say done
