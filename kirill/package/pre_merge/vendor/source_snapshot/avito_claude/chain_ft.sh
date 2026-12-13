#!/bin/bash
# usage: chain_ft.sh RUN  -- wait until RUN finished training (DONE in its log), then fine-tune it on val.
cd ~/avito_claude
RUN=$1
until grep -q '^DONE' logs/$RUN.log 2>/dev/null; do
  if grep -q -E 'Traceback' logs/$RUN.log 2>/dev/null; then echo "$(date -u +%FT%T) $RUN failed, no ft" >> logs/chain.log; exit 1; fi
  sleep 30
done
echo "$(date -u +%FT%T) ft start $RUN" >> logs/chain.log
/opt/conda/bin/python finetune.py --src $RUN --run ${RUN}_ft --epochs 2 --lr 1e-4 >> logs/${RUN}_ft.log 2>&1
echo "$(date -u +%FT%T) ft end $RUN rc=$?" >> logs/chain.log
