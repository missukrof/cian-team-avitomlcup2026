#!/bin/bash
# 08.11 claude: seed141 (m41, d512 x 10) с большим весом и вместе с m39, поверх n7b (val 0.398855 / 0.399022 / 0.398689), CPU.
cd ~/avito_claude
L=logs/m41_blends.log
PY=/opt/conda/bin/python
echo "$(date -u +%T) start" >> $L
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
run(){ [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$3" $PY research_claude/sub_leak_r.py "$2" $1 > logs/$1.log 2>&1; echo "$(date -u +%T) $1 $(grep '+corr' logs/$1.log)" >> $L; }
run q41_h37w6_h41w9 "$CFG" "$H12$(H 37 6)$(H 41 9)"
run q41_h37w6_h41w12 "$CFG" "$H12$(H 37 6)$(H 41 12)"
run q41_h37w6_h39w6_h41w6 "$CFG" "$H12$(H 37 6)$(H 39 6)$(H 41 6)"
run q41_h37w6_h39w6_h41w9 "$CFG" "$H12$(H 37 6)$(H 39 6)$(H 41 9)"
echo DONE >> $L
