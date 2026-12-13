#!/bin/bash
# 08.11 claude: соседние варианты лучшей смеси ночи n7_h12_h37w2 (H12 + 6 линий fut2full seed137 d512 c3 с весом 2), CPU
cd ~/avito_claude
L=logs/n7b_blends.log
PY=/opt/conda/bin/python
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
CFG25='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.25, "ext": true, "z_eps": 0.6}'
run(){ [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$3" $PY research_claude/sub_leak_r.py "$2" $1 > logs/$1.log 2>&1; echo "$(date -u +%T) $1 $(grep '+corr' logs/$1.log)" >> $L; }
run n7b_h12_h37w3 "$CFG" "$H12$(H 37 3)"
run n7b_h12_h37w2_h38w1 "$CFG" "$H12$(H 37 2)$(H 38 1)"
run n7b_h12_h37w2_h38w2 "$CFG" "$H12$(H 37 2)$(H 38 2)"
run n7b_h12_h37w2_k25 "$CFG25" "$H12$(H 37 2)"
echo DONE >> $L
