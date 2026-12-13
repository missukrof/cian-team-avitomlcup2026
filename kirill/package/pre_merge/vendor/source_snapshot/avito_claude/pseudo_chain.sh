#!/bin/bash
# pseudo-label probes on main c3, sequential
cd ~/avito_claude
T=ftval_mainc3_lr3_e1,ftval_mainc3_lr3_e1_s1,ftval_s102c3_lr3_e1
for cfg in "--T 0.5" "--T 0.2" "--hard-k 3" "--T 1.0"; do
  tag=$(echo $cfg | tr -d ' -' | tr '.' 'p')
  echo "$(date +%H:%M:%S) start $tag" >> logs/pseudo_chain.log
  python pseudo_probe.py --src night_dcn_mlm/snapshots/c3 --teacher $T $cfg --out logs/pseudo_$tag.json > logs/pseudo_$tag.log 2>&1
  echo "$(date +%H:%M:%S) end $tag rc=$?" >> logs/pseudo_chain.log
done
