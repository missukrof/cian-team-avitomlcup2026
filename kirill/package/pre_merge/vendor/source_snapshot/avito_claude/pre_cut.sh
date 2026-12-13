#!/bin/bash
# 05.11 ~16:00: shorten phase 1 of h100_pre.sh to STEP steps: when runs/PRE/ckpt.pt reaches STEP, its EMA weights are written as
# runs/PRE/snapshots/c1/model.pt (snapshot format) and the phase-1 process is stopped; h100_pre.sh then starts phase 2 from it.
# usage: pre_cut.sh PRE SCRIPT STEP   log logs/h100_pre.log
cd ~/avito_claude
PRE=$1; SCR=$2; STEP=$3
say() { echo "$(date +%H:%M:%S) $*" >> logs/h100_pre.log; }
until /opt/conda/bin/python -c "
import torch,sys; ck=torch.load('runs/$PRE/ckpt.pt',map_location='cpu',weights_only=False); sys.exit(0 if ck['state']['step']>=$STEP else 1)" 2>/dev/null; do
  sleep 60; pgrep -f "[${SCR:0:1}]${SCR:1} --run $PRE " > /dev/null || exit 0
done
/opt/conda/bin/python - <<PY
import os, torch
ck = torch.load("runs/$PRE/ckpt.pt", map_location="cpu", weights_only=False)
sd = {k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")}
os.makedirs("runs/$PRE/snapshots/c1", exist_ok=True)
torch.save({"state_dict": sd, "args": None, "step": ck["state"]["step"]}, "runs/$PRE/snapshots/c1/model.pt")
print(len(sd), ck["state"]["step"])
PY
say "pre_cut $PRE at $(date +%H:%M) step >= $STEP, snapshot written"
pkill -f "[${SCR:0:1}]${SCR:1} --run $PRE "
