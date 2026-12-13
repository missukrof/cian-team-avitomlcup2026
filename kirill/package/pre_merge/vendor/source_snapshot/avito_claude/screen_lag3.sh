#!/bin/bash
# Screens with the main run paused: old-stats arm resumed from its step-4500 checkpoint, then the lagged-stats arm.
cd ~/avito_claude
MAIN="overnight.py --run night_dcn_mlm"
trap 'pkill -CONT -f "$MAIN"; echo "$(date +%T) main resumed (screens finished)" >> logs/screen_lag.log' EXIT
pkill -STOP -f "$MAIN"
COMMON="--init runs/night_dcn_mlm/snapshots/c1/model.pt --cycles 1 --cycle-steps 6000 --peak 1e-4 --warmup 300 --train-from-day 11 --eval-every 3000 --local-only --workers 8 --amp bf16 --seed 51"
echo "$(date +%T) old arm resume" >> logs/screen_lag.log
/opt/conda/bin/python overnight.py --run scr_recent_old $COMMON --resume >> logs/scr_recent_old.log 2>&1
echo "$(date +%T) old arm rc=$?; lag arm start" >> logs/screen_lag.log
rm -f runs/scr_recent_lag/ckpt.pt
/opt/conda/bin/python overnight.py --run scr_recent_lag $COMMON --train-stats c_stats_lag.npy >> logs/scr_recent_lag.log 2>&1
echo "$(date +%T) lag arm rc=$?" >> logs/screen_lag.log
