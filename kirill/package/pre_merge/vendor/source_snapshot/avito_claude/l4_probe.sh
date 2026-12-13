#!/bin/bash
# LambdaLoss probes on main c4 (next to seed104_old on the same L4): listwise / lambda / mix, lr 3e-5, 1 epoch, OOF over val halves.
# log logs/l4_probe.log
cd ~/avito_claude
L=logs/l4_probe.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
for spec in listwise:1 lambda:1 mix:0.5 mix:2; do
  loss=${spec%%:*}; lam=${spec##*:}; run=p6_c4_${loss}_${lam}
  say "start $run"
  python finetune6.py --src main_t4c4/snapshots/c1 --run $run --lr 3e-5 --epochs 1 --seed 0 --loss $loss --lam $lam >> logs/$run.log 2>&1
  say "$run rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$run.log | tail -1)"
done
say DONE
