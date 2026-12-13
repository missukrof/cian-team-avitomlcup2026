#!/bin/bash
# Permutation averaging probe: seed102_lag c3 scored over 8 candidate orders, then the best blend with c3 replaced.
cd ~/avito_claude
L=logs/tta_c3.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
say start
python3 tta_snap.py --src seed102_lag/snapshots/c3 --run tta8_s102c3 --k 8 >> $L 2>&1
say "tta rc=$?"
B=ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1
for R in seed102_lag/snapshots/c3 tta8_s102c3; do
  say "blend $R"
  python3 blend.py --runs $B,$R:2 2>&1 | grep -v Warning | grep -E "val_all" | head -3 >> $L
done
say DONE
