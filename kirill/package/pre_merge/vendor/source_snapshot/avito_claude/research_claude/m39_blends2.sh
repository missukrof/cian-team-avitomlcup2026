#!/bin/bash
# 08.11 claude: seed139 (m39) поверх лучшей смеси n7b (H12 + m37 w6; val 0.398855, ранняя 0.399022, поздняя 0.398689), CPU.
# Ждёт DONE в logs/night_1108.log (там готовы hm_fut2full_m39c3_s0..5). Правило замены: >= +0.001 val_all и не ниже на обеих половинах.
cd ~/avito_claude
L=logs/m39_blends.log
PY=/opt/conda/bin/python
until grep -q ' DONE$' logs/night_1108.log; do sleep 60; done
echo "$(date -u +%T) start" >> $L
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
run(){ [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$3" $PY research_claude/sub_leak_r.py "$2" $1 > logs/$1.log 2>&1; echo "$(date -u +%T) $1 $(grep '+corr' logs/$1.log)" >> $L; }
run p9_h37w6_h39w3 "$CFG" "$H12$(H 37 6)$(H 39 3)"
run p9_h37w6_h39w6 "$CFG" "$H12$(H 37 6)$(H 39 6)"
run p9_h37w3_h39w3 "$CFG" "$H12$(H 37 3)$(H 39 3)"
run p9_h39w6 "$CFG" "$H12$(H 39 6)"
echo DONE >> $L
