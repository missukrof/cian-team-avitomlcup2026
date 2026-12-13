#!/bin/bash
# L4 05.11: after seed103_ssl - second SSL line on the old item stats (like main), seed 105, same SSL flags.
# log logs/ssl2.log, train log logs/seed105_ssl_old.log, stop before start: touch logs/ssl2.STOP
cd ~/avito_claude
L=logs/ssl2.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
say "wait seed103_ssl"
while pgrep -f '[o]vernight2.py --run seed103_ssl' > /dev/null; do sleep 60; done
while pgrep -f '[f]inetune_t4v10.py' > /dev/null; do sleep 30; done
[ -f logs/ssl2.STOP ] && { say STOP; exit 0; }
say "start seed105_ssl_old"
/opt/conda/bin/python overnight2.py --run seed105_ssl_old --cycles 3 --seed 105 --local-only --workers 4 --amp bf16 \
  --nce 0.1 --span 0.5 --ssl-extra val,test --ssl-every 4 >> logs/seed105_ssl_old.log 2>&1
say "exit seed105_ssl_old rc=$?"
