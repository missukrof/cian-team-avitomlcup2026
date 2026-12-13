#!/bin/bash
# After night_dcn_mlm writes DONE: gentle val fine-tuning of the last snapshot (lr 1e-5, 1 epoch), then blends.
cd ~/avito_claude
until [ -f runs/night_dcn_mlm/DONE ]; do sleep 60; done
echo "$(date +%T) ft start" >> logs/chain.log
/opt/conda/bin/python finetune4.py --src night_dcn_mlm/snapshots/c3 --run night_c3_ftval --lr 1e-5 --epochs 1 >> logs/night_c3_ftval.log 2>&1
echo "$(date +%T) ft end rc=$?" >> logs/chain.log
S=night_dcn_mlm/snapshots
for spec in "night_c3_ftval:1 ftval" "$S/c1:1,$S/c2:1,$S/c3:1,night_c3_ftval:3 snaps_ftval"; do
  set -- $spec
  /opt/conda/bin/python blend.py --runs $1 --out night_${2}_nn >> logs/chain_blend.log 2>&1
  W=$(echo $1 | tr ',' '\n' | awk -F: '{s+=$2} END {print s}')
  /opt/conda/bin/python blend.py --runs $1 --extra ext/codex_v11.parquet:$W --out night_${2}_nn05_v11_05 >> logs/chain_blend.log 2>&1
  /opt/conda/bin/python blend.py --runs $1 --extra ext/codex_v11.parquet:$(awk "BEGIN{print $W*0.667}") --out night_${2}_nn06_v11_04 >> logs/chain_blend.log 2>&1
done
cp submissions/night_ftval_* submissions/night_snaps_ftval_* ${SHARED:-$HOME/shared}/kirill/avito_night2/submissions/
cp -r runs/night_c3_ftval ${SHARED:-$HOME/shared}/kirill/avito_night2/runs/
echo "$(date +%T) chain done" >> logs/chain.log
