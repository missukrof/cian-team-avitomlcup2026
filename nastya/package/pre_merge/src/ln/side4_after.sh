#!/usr/bin/env bash
A=${WORK_ROOT:-.}/alt_2026-11-27; L=$A/run_ln/ln_driver_a.log
ended() { sed -n '/t1: training/,$p' "$L" | grep -q "LN ALL DONE\|STOP" || ! pgrep -f "[c]olab_ln.sh" > /dev/null; }
until ended; do sleep 120; done
echo "[$(date -u +%FT%TZ)] queue: the chain has ended, starting t4c then n1" >> $A/run_ln/side.log
bash $A/side2_h100.sh t4c
bash $A/side2_h100.sh n1
