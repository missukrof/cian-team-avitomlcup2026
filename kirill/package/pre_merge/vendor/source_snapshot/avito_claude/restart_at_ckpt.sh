#!/bin/bash
# wait for the step-3000 checkpoint, then stop overnight.py; night.sh relaunches it with --resume and the new code
R=~/avito_claude/runs/night_dcn_mlm
until grep -q '"step": 3000' $R/train.jsonl; do sleep 5; done
sleep 20
python3 - <<'PY'
import torch; s = torch.load("work/avito_claude/runs/night_dcn_mlm/ckpt.pt", map_location="cpu", weights_only=False)["state"]; print("ckpt step", s["step"])
PY
pkill -f "overnight.py --run night_dcn_mlm" && echo "$(date +%T) stopped for new bucketing" >> ~/avito_claude/logs/night.log
