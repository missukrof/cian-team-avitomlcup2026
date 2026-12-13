#!/bin/bash
# 05.11 L4 night queue: seed108 to c3 (running) -> seed117_pre1_nce3 (mask pretraining) 3 cycles; snapshots fine-tuned and blended against
# the current best (N + seed108 c2 + seed103 c3/c4) by snap_eval2.sh. log logs/l4_queue.log, stop: touch logs/l4_queue.STOP
cd ~/avito_claude
L=logs/l4_queue.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
while pgrep -f "[o]vernight2.py --run seed108_ssl_nce3 " > /dev/null; do sleep 60; done
say "seed108 done: $(grep -h '"snapshot"' runs/seed108_ssl_nce3/train.jsonl | grep -o '"val_all": [0-9.]*' | tr '\n' ' ')"
[ -f logs/l4_queue.STOP ] && { say STOP; exit 0; }
setsid bash l4_run.sh seed117_pre1_nce3 117 --init runs/pre1_mask/snapshots/c1/model.pt --nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 < /dev/null > /dev/null 2>&1 &
say "start seed117"
sleep 120
bash snap_eval2.sh seed108_ssl_nce3 n3a 3
bash snap_eval2.sh seed117_pre1_nce3 m17 1 2 3
say DONE
