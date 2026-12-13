#!/bin/bash
# usage: chain_ft3.sh RUN -- after RUN finished, gentle fine-tuning on val only (lr 1e-5, 1 epoch).
cd ~/avito_claude
RUN=$1
until grep -q '^DONE' logs/$RUN.log 2>/dev/null; do
  if grep -q Traceback logs/$RUN.log 2>/dev/null; then echo "$(date +%T) $RUN failed" >> logs/chain.log; exit 1; fi
  sleep 60
done
echo "$(date +%T) ft3 start $RUN" >> logs/chain.log
/opt/conda/bin/python finetune3.py --src $RUN --run ${RUN}_ftval --lr 1e-5 --epochs 1 >> logs/${RUN}_ftval.log 2>&1
echo "$(date +%T) ft3 end $RUN rc=$?" >> logs/chain.log
