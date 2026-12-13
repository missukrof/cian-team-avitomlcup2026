#!/bin/bash
# 08.11 claude: seed140 (m40, d640 x 8) поверх q41_h37w6_h39w6_h41w6 (val 0.399799 / 0.400468 / 0.399132, public 0.396288), CPU.
# Ждёт DONE в logs/big_40.log (там готовы hm_fut2full_m40c3_s0..5).
cd ~/avito_claude
L=logs/m40_blends.log
PY=/opt/conda/bin/python
until grep -q ' DONE$' logs/big_40.log; do sleep 60; done
echo "$(date -u +%T) start" >> $L
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
B="$H12$(H 37 6)$(H 39 6)$(H 41 6)"
run(){ [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$3" $PY research_claude/sub_leak_r.py "$2" $1 > logs/$1.log 2>&1; echo "$(date -u +%T) $1 $(grep '+corr' logs/$1.log)" >> $L; }
run r40_q41_h40w6 "$CFG" "$B$(H 40 6)"
run r40_q41_h40w3 "$CFG" "$B$(H 40 3)"
run r40_q41_h40w9 "$CFG" "$B$(H 40 9)"
run r40_h37w6_h41w6_h40w6 "$CFG" "$H12$(H 37 6)$(H 41 6)$(H 40 6)"
echo DONE >> $L
