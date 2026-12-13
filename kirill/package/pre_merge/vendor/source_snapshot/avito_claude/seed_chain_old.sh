#!/bin/bash
# usage: seed_chain_old.sh SEED WAIT_RUN -- independent model from scratch on the old item stats (as main), 3 SGDR cycles,
# then val fine-tuning (lr 3e-5, 1 epoch, seeds 0 and 1) of c2 and c3. Starts after runs/WAIT_RUN/DONE. Log: logs/seed_chain_old.log
cd ~/avito_claude
S=$1; RUN=seed${S}_old; L=logs/seed_chain_old.log
say() { echo "$(date +%T) seed $S $*" >> $L; }
until [ -f runs/$2/DONE ]; do sleep 60; done
say "start after $2"
PY=/opt/conda/bin/python
for i in 1 2 3 4; do
  [ -f runs/$RUN/DONE ] && break
  say "train try $i"
  $PY overnight.py --run $RUN --resume --cycles 3 --seed $S --local-only --workers 4 --amp bf16 >> logs/$RUN.log 2>&1
  say "train rc=$?"; sleep 20
done
[ -f runs/$RUN/DONE ] || { say FAILED; exit 1; }
for c in c3 c2; do for k in 0 1; do
  $PY finetune4.py --src $RUN/snapshots/$c --run ftval_s${S}old${c}_lr3_e1_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_s${S}old.log 2>&1
  say "ftval $c seed $k rc=$?"
done; done
mkdir -p ${SHARED:-$HOME/shared}/kirill/avito_night2/runs_h100 && cp -r runs/$RUN ${SHARED:-$HOME/shared}/kirill/avito_night2/runs_h100/
say done
