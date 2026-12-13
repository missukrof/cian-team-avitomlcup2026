#!/bin/bash
# 05.11 L4 night queue v2 (replaces l4_queue.sh): seed108 to c3 -> Fable pair (mask pretraining 6000 + ranking, same seed;
# control vs --nce-excl 4) in parallel to ranking eval 12000; excl below control at 6000 -> both stop. Then the winner continues:
# excl4 if it leads control at 12000 by >= 0.0005, else seed117_pre1_nce3. seed108 c3 and night-line snapshots go through snap_eval2.sh.
# log logs/l4_queue2.log, stop: touch logs/l4_queue2.STOP
cd ~/avito_claude
L=logs/l4_queue2.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
PY=/opt/conda/bin/python
ev() { grep -h "\"event\": \"eval\", \"step\": $2," runs/$1/train.jsonl 2>/dev/null | grep -o '"val_all": [0-9.]*' | head -1 | cut -d' ' -f2; }
alive() { pgrep -f "[f]able_overnight3.py --run $1 " > /dev/null; }
COMMON="--cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume"
PRE="--pretrain 6000 --pretrain-every 2 --pretrain-nce 1.0 --pretrain-mlm 0.3 --pretrain-cut 0 --eval-every 6000"
RANK="--nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0"
CTL=seed126_preM6k_ctl; EX=seed127_preM6k_excl4
while pgrep -f "[o]vernight2.py --run seed108_ssl_nce3 " > /dev/null; do sleep 60; done
say "seed108 done: $(grep -h '"snapshot"' runs/seed108_ssl_nce3/train.jsonl | grep -o '"val_all": [0-9.]*' | tr '\n' ' ')"
[ -f logs/l4_queue2.STOP ] && { say STOP; exit 0; }
setsid $PY fable_overnight3.py --run $CTL --seed 126 $COMMON $PRE $RANK < /dev/null >> logs/$CTL.log 2>&1 &
setsid $PY fable_overnight3.py --run $EX --seed 126 $COMMON $PRE $RANK --nce-excl 4 < /dev/null >> logs/$EX.log 2>&1 &
say "start $CTL, $EX"
( sleep 120; bash snap_eval2.sh seed108_ssl_nce3 n3a 3 ) &
for s in 6000 12000; do
  until [ -n "$(ev $CTL $s)" ] && [ -n "$(ev $EX $s)" ]; do sleep 60; { alive $CTL && alive $EX; } || { say "pair line died"; break 2; }; done
  c=$(ev $CTL $s); e=$(ev $EX $s); say "at $s ctl $c excl4 $e"
  if [ $s = 6000 ] && python3 -c "import sys; sys.exit(0 if $e < $c else 1)"; then say "excl4 below control at 6000, stop pair"; break; fi
done
pkill -f "[f]able_overnight3.py --run $CTL "; pkill -f "[f]able_overnight3.py --run $EX "; sleep 20
[ -f logs/l4_queue2.STOP ] && { say STOP; exit 0; }
c=$(ev $CTL 12000); e=$(ev $EX 12000)
if [ -n "$c" ] && [ -n "$e" ] && python3 -c "import sys; sys.exit(0 if $e - $c >= 0.0005 else 1)"; then
  say "continue $EX to 3 cycles"
  setsid $PY fable_overnight3.py --run $EX --seed 126 $COMMON $PRE $RANK --nce-excl 4 < /dev/null >> logs/$EX.log 2>&1 &
  sleep 120; bash snap_eval2.sh $EX x27 1 2 3
else
  say "continue seed117_pre1_nce3"
  setsid bash l4_run.sh seed117_pre1_nce3 117 --init runs/pre1_mask/snapshots/c1/model.pt --nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 < /dev/null > /dev/null 2>&1 &
  sleep 120; bash snap_eval2.sh seed117_pre1_nce3 m17 1 2 3
fi
wait
say DONE
