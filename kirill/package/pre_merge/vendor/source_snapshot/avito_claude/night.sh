#!/bin/bash
# Overnight watchdog: restore if needed, then keep (re)starting the resumable training until it writes DONE.
cd ~/avito_claude
exec 9>work/tmp/avito_night.lock
flock -n 9 || { echo "$(date +%T) another night.sh is running" >> logs/night.log; exit 0; }
# /tmp is wiped when the pod restarts, so the marker lives there
[ -f work/tmp/avito_claude/RESTORED ] || bash ~/avito_claude/restore_t4.sh
[ -f work/tmp/avito_claude/RESTORED ] || { echo "$(date +%T) restore failed" >> logs/night.log; exit 1; }
AMP=$(/opt/conda/bin/python -c "import torch; print('bf16' if torch.cuda.get_device_capability()[0] >= 8 else 'fp16')")
RUN=night_dcn_mlm
mkdir -p runs/$RUN
# a checkpoint from a previous pod (copied to shared on every save) lets the run continue after a server switch
if [ ! -f runs/$RUN/ckpt.pt ] && [ -f ${SHARED:-$HOME/shared}/kirill/avito_night2/runs/ckpt.pt ]; then
  cp ${SHARED:-$HOME/shared}/kirill/avito_night2/runs/ckpt.pt runs/$RUN/ckpt.pt
  cp -rn ${SHARED:-$HOME/shared}/kirill/avito_night2/runs/snapshots runs/$RUN/ 2>/dev/null
  echo "$(date +%T) resumed checkpoint from shared" >> logs/night.log
fi
INIT=runs/f1_dcn_mlm_s31/model.pt
[ -f $INIT ] || INIT=runs/u7_d384_l6_stats_dcn/model.pt
for i in $(seq 1 30); do
  [ -f runs/$RUN/DONE ] && break
  echo "$(date +%T) launch $i" >> logs/night.log
  /opt/conda/bin/python overnight.py --run $RUN --init $INIT --resume --cycles 3 --amp $AMP "$@" >> logs/$RUN.log 2>&1
  echo "$(date +%T) exit rc=$?" >> logs/night.log
  sleep 60
done
echo "$(date +%T) night finished" >> logs/night.log
