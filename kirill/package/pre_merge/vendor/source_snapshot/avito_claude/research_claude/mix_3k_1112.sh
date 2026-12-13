#!/bin/bash
# 12.11 claude: mixes with the three lines of the K3 kind (147, 149 - input K3; 150 - presence flag and own item vectors) over s42 and t43.
# Definitions copied from line_tail_1110.sh. Log logs/mix_3k_1112.log; subs research_claude/subs/u3k_*; eval research_claude/lastfeed/eval_u3k.json.
cd ~/avito_claude; PY=/opt/conda/bin/python; L=logs/mix_3k_1112.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
S42="$H12$(H 37 6)$(H 39 6)$(H 41 6)$(H 40 6)$(H 42 6)"; T43="$S42$(H 43 6)"
bl() { [ -e research_claude/subs/$1.parquet ] && { say "$1 exists"; return; }; ADJ_DIR=research_claude/adj ADD_RUNS="$2" $PY research_claude/sub_leak_r.py "$CFG" $1 > logs/$1.log 2>&1; say "$1 $(grep '+corr' logs/$1.log)"; }
say start
bl u3k_s42_h47w2_h49w2_h50w2 "$S42$(H 47 2)$(H 49 2)$(H 50 2)" & bl u3k_s42_h47w3_h49w3_h50w3 "$S42$(H 47 3)$(H 49 3)$(H 50 3)" & bl u3k_t43_h47w2_h49w2_h50w2 "$T43$(H 47 2)$(H 49 2)$(H 50 2)" & bl u3k_t43_h47w3_h49w3_h50w3 "$T43$(H 47 3)$(H 49 3)$(H 50 3)" & wait
bl u3k_t43_h49w3_h50w3 "$T43$(H 49 3)$(H 50 3)" & bl u3k_t43_h49w6_h50w6 "$T43$(H 49 6)$(H 50 6)" & wait
[ -e research_claude/lastfeed/eval_u3k.json ] && { say "eval exists"; exit 0; }
TAG=u3k $PY research_claude/lastfeed_eval.py u3k_s42_h47w2_h49w2_h50w2 u3k_s42_h47w3_h49w3_h50w3 u3k_t43_h47w2_h49w2_h50w2 u3k_t43_h47w3_h49w3_h50w3 u3k_t43_h49w3_h50w3 u3k_t43_h49w6_h50w6 > logs/lastfeed_u3k.log 2>&1
say DONE
