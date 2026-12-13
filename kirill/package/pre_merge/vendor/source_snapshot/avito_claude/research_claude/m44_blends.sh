# 09.11 claude: смеси второй линии set-MLM (m44, seed144) поверх t43_s42_h43w6 (val 0.400947 / 0.401427 / 0.400468). Ждёт DONE в logs/big_44.log.
cd ~/avito_claude; L=logs/m44_blends.log; PY=/opt/conda/bin/python
until grep -q ' DONE$' logs/big_44.log 2>/dev/null; do sleep 120; done
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
run(){ [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$3" $PY research_claude/sub_leak_r.py "$2" $1 > logs/$1.log 2>&1; echo "$(date -u +%T) $1 $(grep '+corr' logs/$1.log)" >> $L; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
B="$H12$(H 37 6)$(H 39 6)$(H 41 6)$(H 40 6)$(H 42 6)$(H 43 6)"
echo "$(date -u +%T) start" >> $L
run t44_t43_h44w3 "$CFG" "$B$(H 44 3)"
run t44_t43_h44w6 "$CFG" "$B$(H 44 6)"
run t44_t43_h44w9 "$CFG" "$B$(H 44 9)"
echo "$(date -u +%T) base t43_s42_h43w6: val_all 0.400947 early 0.401427 late 0.400468; s42_q41_h40w6_h42w6 (public 0.397554): 0.400176 / 0.400846 / 0.399509" >> $L
echo DONE >> $L
