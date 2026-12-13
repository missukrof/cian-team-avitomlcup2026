#!/bin/bash
# usage: after_snapshot.sh RUN CYCLE -- blend all snapshots so far, write submissions, copy everything to shared.
# V11 weight relative to the summed network weight C: 1.0 -> networks 0.5 / V11 0.5, 0.667 -> networks 0.6 / V11 0.4.
cd ~/avito_claude
RUN=$1; C=$2
SNAPS=$(ls -d runs/$RUN/snapshots/c* | sed 's#runs/##' | sed 's/$/:1/' | paste -sd, -)
/opt/conda/bin/python blend.py --runs $SNAPS --out ${RUN}_c${C}_nn >> logs/after_snapshot.log 2>&1
/opt/conda/bin/python blend.py --runs $SNAPS --extra ext/codex_v11.parquet:$(awk "BEGIN{print $C*1.0}") --out ${RUN}_c${C}_nn05_v11_05 >> logs/after_snapshot.log 2>&1
/opt/conda/bin/python blend.py --runs $SNAPS --extra ext/codex_v11.parquet:$(awk "BEGIN{print $C*0.667}") --out ${RUN}_c${C}_nn06_v11_04 >> logs/after_snapshot.log 2>&1
D=${SHARED:-$HOME/shared}/kirill/avito_night2; mkdir -p $D/runs $D/submissions
cp -r runs/$RUN/snapshots runs/$RUN/train.jsonl runs/$RUN/config.json $D/runs/ 2>/dev/null
cp runs/$RUN/ckpt.pt $D/runs/ckpt.pt
cp submissions/${RUN}_c${C}_* $D/submissions/
echo "$(date +%T) snapshot $C blended and copied" >> logs/after_snapshot.log
