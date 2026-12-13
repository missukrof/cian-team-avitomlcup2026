#!/bin/bash
# Sequential screening: each line of ~/avito_claude/screens.txt is "NAME|extra args"; 6000 steps, same short schedule, one run on the GPU at a time.
cd ~/avito_claude
COMMON="--arch unified --d 384 --layers 6 --heads 8 --stats --lr 3e-4 --bf16 --max-steps 6000 --warmup 600 --eval-every 3000 --workers 8 --seed 21 --attn-dropout 0"
while true; do
  line=$(grep -v '^#' screens.txt | grep -v -F -f <(cat screens_done.txt 2>/dev/null; echo '@@none@@') | head -1)
  [ -z "$line" ] && { sleep 20; continue; }
  name=${line%%|*}; extra=${line#*|}
  echo "$(date +%T) start $name" >> logs/screens.log
  /opt/conda/bin/python train_nn_v8.py --run scr_$name $COMMON $extra >> logs/scr_$name.log 2>&1
  echo "$name|$extra" >> screens_done.txt
  echo "$(date +%T) end $name $(grep EVAL logs/scr_$name.log | tail -1 | cut -c1-120)" >> logs/screens.log
done
