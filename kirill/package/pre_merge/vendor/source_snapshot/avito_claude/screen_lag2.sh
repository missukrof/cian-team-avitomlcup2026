#!/bin/bash
# The lagged-stats arm did not fit next to the paused main run and the old-stats arm: run it after the old-stats arm,
# keeping the main run paused (screen_lag.sh resumes it when the old arm finishes; pause it again right away).
cd ~/avito_claude
MAIN="overnight.py --run night_dcn_mlm"
until [ -f runs/scr_recent_old/DONE ]; do sleep 20; done
sleep 5
trap 'pkill -CONT -f "$MAIN"; echo "$(date +%T) main resumed (lag arm finished)" >> logs/screen_lag.log' EXIT
pkill -STOP -f "$MAIN"; echo "$(date +%T) main paused for lag arm" >> logs/screen_lag.log
rm -f runs/scr_recent_lag/ckpt.pt
/opt/conda/bin/python overnight.py --run scr_recent_lag --init runs/night_dcn_mlm/snapshots/c1/model.pt --cycles 1 --cycle-steps 6000 --peak 1e-4 --warmup 300 --train-from-day 11 --eval-every 3000 --local-only --workers 8 --amp bf16 --seed 51 --train-stats c_stats_lag.npy >> logs/scr_recent_lag.log 2>&1
echo "$(date +%T) lag arm done rc=$?" >> logs/screen_lag.log
