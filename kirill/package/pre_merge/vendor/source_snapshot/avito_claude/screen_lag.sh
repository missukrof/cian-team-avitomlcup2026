#!/bin/bash
# After the cycle-1 snapshot of night_dcn_mlm: pause it, fine-tune the snapshot on train days >= 11 twice in parallel
# (old item stats vs time-lagged item stats), then resume the main run whatever happens.
cd ~/avito_claude
MAIN="overnight.py --run night_dcn_mlm"
until [ -f runs/night_dcn_mlm/snapshots/c1/test_scores.npy ]; do sleep 30; done; sleep 30
trap 'pkill -CONT -f "$MAIN"; echo "$(date +%T) main resumed" >> logs/screen_lag.log' EXIT
pkill -STOP -f "$MAIN"; echo "$(date +%T) main paused" >> logs/screen_lag.log
COMMON="--init runs/night_dcn_mlm/snapshots/c1/model.pt --cycles 1 --cycle-steps 6000 --peak 1e-4 --warmup 300 --train-from-day 11 --eval-every 3000 --local-only --workers 6 --amp bf16 --seed 51"
/opt/conda/bin/python overnight.py --run scr_recent_old $COMMON >> logs/scr_recent_old.log 2>&1 &
/opt/conda/bin/python overnight.py --run scr_recent_lag $COMMON --train-stats c_stats_lag.npy >> logs/scr_recent_lag.log 2>&1 &
wait
echo "$(date +%T) screens done" >> logs/screen_lag.log
