cd ~/avito_claude; L=logs/m42_blends2.log; PY=/opt/conda/bin/python
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
run(){ [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$3" $PY research_claude/sub_leak_r.py "$2" $1 > logs/$1.log 2>&1; echo "$(date -u +%T) $1 $(grep '+corr' logs/$1.log)" >> $L; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
B="$H12$(H 37 6)$(H 39 6)$(H 41 6)"
echo "$(date -u +%T) start" >> $L
run s42_q41_h42w12 "$CFG" "$B$(H 42 12)"
run s42_q41_h42w15 "$CFG" "$B$(H 42 15)"
run s42_q41_h42w20 "$CFG" "$B$(H 42 20)"
echo DONE >> $L
