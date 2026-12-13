#!/bin/bash
# H100 05.11, next to h100_ssl.sh: after the restore - trunc.sh 10, then ft_coldw.sh; ssl_lo.sh and ssl_c2eval.sh wait for SSL c2.
# log logs/h100_post.log
cd ~/avito_claude
say() { echo "$(date -u +%H:%M:%S) $*" >> logs/h100_post.log; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say restored
nohup bash ssl_lo.sh > /dev/null 2>&1 &
nohup bash ssl_c2eval.sh > /dev/null 2>&1 &
bash trunc.sh 10; say "trunc done"
bash ft_coldw.sh; say "coldw done"
