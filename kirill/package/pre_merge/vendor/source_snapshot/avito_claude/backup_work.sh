#!/bin/bash
# Copy ~/work and ~/avito_claude to the shared bucket before the home disk is wiped; per-item parallel cp, log per item.
D=${SHARED:-$HOME/shared}/kirill
W=$D/work_backup_2026-11-02
A=$D/avito_claude_2026-11-02
L=~/backup_logs
mkdir -p $W $A $L
echo "$(date +%T) start" > $L/main.log
cp -a ~/avito_claude/. $A/ > $L/avito_claude.log 2>&1 && echo "$(date +%T) avito_claude ok" >> $L/main.log &
for item in ~/work/* ~/work/.[!.]*; do
  [ -e "$item" ] || continue
  name=$(basename "$item")
  ( cp -a "$item" "$W/" > "$L/work_$name.log" 2>&1 && echo "$(date +%T) work/$name ok" >> $L/main.log || echo "$(date +%T) work/$name FAILED" >> $L/main.log ) &
done
wait
echo "$(date +%T) all done" >> $L/main.log
