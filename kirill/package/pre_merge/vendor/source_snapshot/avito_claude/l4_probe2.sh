#!/bin/bash
# Paired check of listwise vs mix (listwise + lam*lambda) on main c4, seeds 1-2; plus mix lam 4 seed 0. log logs/l4_probe.log
cd ~/avito_claude
L=logs/l4_probe.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
for spec in mix:2:1 listwise:1:1 mix:2:2 listwise:1:2 mix:4:0; do
  IFS=: read loss lam seed <<< "$spec"; run=p6_c4_${loss}_${lam}_s$seed
  say "start $run"
  python finetune6.py --src main_t4c4/snapshots/c1 --run $run --lr 3e-5 --epochs 1 --seed $seed --loss $loss --lam $lam >> logs/$run.log 2>&1
  say "$run rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$run.log | tail -1)"
done
say DONE2
