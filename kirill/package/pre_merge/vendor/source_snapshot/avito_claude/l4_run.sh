#!/bin/bash
# 05.11 L4: resume one line. Usage: bash l4_run.sh NAME SEED ARGS...   log logs/l4_run.log
cd ~/avito_claude
L=logs/l4_run.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
name=$1 seed=$2; shift 2
say "start $name $*"
/opt/conda/bin/python overnight2.py --run $name --seed $seed --cycles 3 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --resume "$@" >> logs/$name.log 2>&1
say "exit $name rc=$? $(grep -h '"snapshot"' runs/$name/train.jsonl | grep -o '"val_all": [0-9.]*' | tr '\n' ' ')"
