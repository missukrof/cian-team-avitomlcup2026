#!/bin/bash
# Ждёт конца idq_t4.sh (строка DONE после старта T4/L4), затем продолжает seed104_lag.
cd ~/avito_claude
say() { echo "$(date +%T) $*" >> logs/after_idq.log; }
say "wait idq_t4"
while pgrep -f '[i]dq_t4.sh' > /dev/null; do sleep 60; done
say "idq_t4 finished: $(tail -1 logs/idq.log)"
[ -f work/tmp/avito_claude/RESTORED ] || { say "no RESTORED, stop"; exit 1; }
pgrep -f '[o]vernight_t4.py --run seed104_lag' > /dev/null && { say "seed104 already running"; exit 0; }
say "start seed104_lag resume"
python3 overnight_t4.py --run seed104_lag --resume --cycles 3 --seed 104 --train-stats c_stats_lag.npy --amp fp16 --local-only --workers 8 >> logs/seed104_lag.log 2>&1
say "seed104_lag rc=$?"
