#!/usr/bin/env bash
set -uo pipefail
T=tmp/fmlw; H=work/hack; LOG=$H/fmlw_f.log
say() { printf "[%s] %s\n" "$(date -u +%FT%T)" "$*" | tee -a $LOG; }
busy() { pgrep -f "[u]5pop_l4.sh|[l]4_s397.sh|[a]vito_ranker_v5.cli|[a]vito_ranker_v8" >/dev/null; }
say "FMLW-F waiting for u5pop + S397 + trainers"
while busy; do sleep 300; done; sleep 120; while busy; do sleep 300; done
until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 40 ]; do sleep 300; done
say "FMLW-F start"
cd $T/stage; export PYTHONPATH=.; PY=$H/avito-ranker/.venv/bin/python
r() { say "== $*"; "$PY" -u scripts/fm_lw.py "$@" 2>&1 | grep --line-buffered -v Warning >> $T/fmlw_f.log; return ${PIPESTATUS[0]}; }
r worlds --data $H/files/competition --cache $T/cache --procs 8 --only $(seq -s, 0 49),68,69,70,71,72,73 --full 68,69,70,71,72,73 || { say "FMLW-F FAILED worlds"; exit 1; }
for a in x48f l48f; do (OMP_NUM_THREADS=8 r fit --cache $T/cache --out $T/out --arms $a --valid-worlds 68,69 > $T/fit_$a.log 2>&1) & done; wait
grep -h "fit x48f\|fit l48f" $T/fmlw_f.log | tee -a $LOG
r report --cache $T/cache --out $T/out || { say "FMLW-F FAILED report"; exit 1; }
grep "R1" $T/fmlw_f.log | tail -8 >> $LOG
PASS=$("$PY" -c "import json;v=json.load(open('$T/out/r1_report.json'))['verdict'];print(','.join(k.split()[1] for k,x in v.items() if x and k.startswith('R1-X') and k.endswith('f')))")
if [ -n "$PASS" ]; then r score --data $H/files/competition --out $T/out --arms "$PASS" || say "FMLW-F score failed"; fi
cd $T && tar czf results_fmlw_f.tgz out/r1_report.json out/*/fm.json out/x48f out/l48f fmlw_f.log fit_*.log 2>/dev/null
F=$(df -Pm . | awk 'NR==2{print $4}'); S=$(du -m $T/results_fmlw_f.tgz | cut -f1)
if [ $((F - S)) -ge 800 ]; then cp $T/results_fmlw_f.tgz $H/ && sha256sum $H/results_fmlw_f.tgz > $H/results_fmlw_f.tgz.sha256; W=home; else W=tmp-only; fi
say "FMLW-F DONE pass=[$PASS] archive ${S} MB -> $W"
