#!/bin/bash
# 06.11: seed128 по рецепту seed117 (init pre1_mask c1) + оценка снимков; стоп если eval 12000 < 0.3800
cd ~/avito_claude
L=logs/l4_s128.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
R=seed128_pre1_nce3
say "start $R"
bash l4_run.sh $R 128 --init runs/pre1_mask/snapshots/c1/model.pt --nce 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 &
sleep 120
bash snap_eval2.sh $R m28 1 2 3 >> $L 2>&1 &
while pgrep -f "overnight2.py --run $R " >/dev/null; do
  v=$(grep -h '"eval"' runs/$R/train.jsonl 2>/dev/null | grep '"step": 12000,' | grep -o '"val_all": [0-9.]*' | cut -d' ' -f2)
  if [ -n "$v" ]; then
    if python3 -c "import sys; sys.exit(0 if $v < 0.3800 else 1)"; then say "prune $R at 12000 $v"; pkill -f "overnight2.py --run [s]eed128_pre1_nce3 "; break; fi
    say "pass 12000 $v"; break
  fi
  sleep 120
done
wait
say DONE
