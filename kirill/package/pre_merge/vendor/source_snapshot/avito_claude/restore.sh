#!/bin/bash
# Restore the Avito working set on a fresh hub pod from ${SHARED:-$HOME/shared}/kirill and re-pack arrays.
# Usage on the hub: bash ~/avito_claude/restore.sh  (after uploading this file and the latest *.py)
set -e
LOG=~/restore.log
echo "$(date +%T) start" >> $LOG
mkdir -p ~/avito_claude ~/avito_jupyter_bundle/work/data ~/backup_logs
cp -an ${SHARED:-$HOME/shared}/kirill/avito_claude_2026-11-02/. ~/avito_claude/
echo "$(date +%T) avito_claude restored" >> $LOG
cp -a ${SHARED:-$HOME/shared}/kirill/avito_competition_data/competition ~/avito_jupyter_bundle/work/data/
echo "$(date +%T) competition data restored" >> $LOG
# the train embedding table did not fully reach S3: re-fetch only files whose size or marker does not match
cd ~/avito_jupyter_bundle/work
/opt/conda/bin/python ~/avito_claude/download_data_codex.py --root data --train-shards 0 --workers 24 >> $LOG 2>&1
echo "$(date +%T) download check done" >> $LOG
cd ~/avito_claude
/opt/conda/bin/python pack.py val,test,train 14 >> $LOG 2>&1
echo "$(date +%T) packed" >> $LOG
