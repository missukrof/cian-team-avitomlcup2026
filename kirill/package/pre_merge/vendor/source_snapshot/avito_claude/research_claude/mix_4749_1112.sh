#!/bin/bash
# 12.11 claude: mixes with the two K3 lines 147 and 149 over s42 and t43, weights 2 and 3 per line (definitions copied from line_tail_1110.sh),
# evaluation by the last val feeds (research_claude/lastfeed_eval.py). Log logs/mix_4749_1112.log; subs research_claude/subs/u4749_*; eval research_claude/lastfeed/eval_u4749.json.
cd ~/avito_claude; PY=/opt/conda/bin/python; L=logs/mix_4749_1112.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
S42="$H12$(H 37 6)$(H 39 6)$(H 41 6)$(H 40 6)$(H 42 6)"; T43="$S42$(H 43 6)"
bl() { [ -e research_claude/subs/$1.parquet ] && { say "$1 exists"; return; }; ADJ_DIR=research_claude/adj ADD_RUNS="$2" $PY research_claude/sub_leak_r.py "$CFG" $1 > logs/$1.log 2>&1; say "$1 $(grep '+corr' logs/$1.log)"; }
say start
bl u4749_s42_h47w2_h49w2 "$S42$(H 47 2)$(H 49 2)" & bl u4749_s42_h47w3_h49w3 "$S42$(H 47 3)$(H 49 3)" & bl u4749_t43_h47w2_h49w2 "$T43$(H 47 2)$(H 49 2)" & bl u4749_t43_h47w3_h49w3 "$T43$(H 47 3)$(H 49 3)" & wait
[ -e research_claude/lastfeed/eval_u4749.json ] && { say "eval exists"; exit 0; }
TAG=u4749 $PY research_claude/lastfeed_eval.py u4749_s42_h47w2_h49w2 u4749_s42_h47w3_h49w3 u4749_t43_h47w2_h49w2 u4749_t43_h47w3_h49w3 > logs/lastfeed_u4749.log 2>&1
grep -h '"corr"' logs/lastfeed_u4749.log | cut -c1-400 >> $L
say DONE
