#!/bin/bash
# 10.11 claude: хвост линии (как research_claude/m44_fast.sh): ждёт снимок c3, дообучает fut2full_m<TAG>c3_s0..5 по три параллельно, hm_,
# смеси поверх s42 и t43 с весом новой линии 3 и 6, оценка по последним лентам val (research_claude/lastfeed_eval.py).
# line_tail_1110.sh TAG NAME [FT]   FT - скрипт дообучения (по умолчанию research_claude/ft_fut2.py; для снимков с K3 - research_fable2/k3_ft_fut2.py)
# Лог logs/line_tail_<TAG>.log; смеси research_claude/subs/u<TAG>_{s42,t43}_h<TAG>w{3,6}; итог research_claude/lastfeed/eval_u<TAG>.json.
TAG=$1; NAME=$2; FT=${3:-research_claude/ft_fut2.py}
cd ~/avito_claude; PY=/opt/conda/bin/python; L=logs/line_tail_$TAG.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
say "start tail $TAG $NAME $FT"
until [ -f runs/$NAME/snapshots/c3/test_scores.npy ]; do [ -f runs/$NAME/PRUNED ] && { say "pruned, no tail"; exit 0; }; sleep 30; done
say "c3 ready $(grep -h '"snapshot"' runs/$NAME/train.jsonl | grep '"cycle": 3,' | grep -o '"val_all": [0-9.]*')"
ft() { r=fut2full_m${TAG}c3_s$1; [ -f runs/$r/test_scores.npy ] || $PY $FT --src $NAME/snapshots/c3 --run $r --seed $1 --full-p 1.0 >> logs/$r.log 2>&1; say "$r rc=$? $(tail -c 300 logs/$r.log | grep -o '"val_all": [0-9.]*' | tail -1)"; }
ft 0 & ft 1 & ft 2 & wait
ft 3 & ft 4 & ft 5 & wait
$PY research_claude/mk_hmatch.py $(for s in 0 1 2 3 4 5; do echo -n "fut2full_m${TAG}c3_s$s "; done) >> $L 2>&1
H12=""; for m in 30 33; do for s in 0 1 2 3 4 5; do H12="$H12,hm_fut2full_m${m}c3_s$s:1"; done; done
H(){ local o=""; for s in 0 1 2 3 4 5; do o="$o,hm_fut2full_m$1c3_s$s:$2"; done; echo "$o"; }
CFG='{"ver": "leak4", "avg_with": ["leak3", "leak5"], "k": 0.3, "ext": true, "z_eps": 0.6}'
S42="$H12$(H 37 6)$(H 39 6)$(H 41 6)$(H 40 6)$(H 42 6)"; T43="$S42$(H 43 6)"
bl() { [ -f research_claude/subs/$1.parquet ] || ADJ_DIR=research_claude/adj ADD_RUNS="$2" $PY research_claude/sub_leak_r.py "$CFG" $1 > logs/$1.log 2>&1; say "$1 $(grep '+corr' logs/$1.log)"; }
bl u${TAG}_s42_h${TAG}w3 "$S42$(H $TAG 3)" & bl u${TAG}_s42_h${TAG}w6 "$S42$(H $TAG 6)" & bl u${TAG}_t43_h${TAG}w3 "$T43$(H $TAG 3)" & bl u${TAG}_t43_h${TAG}w6 "$T43$(H $TAG 6)" & wait
say "base s42: val 0.400176 / 0.400846 / 0.399509, last feeds 0.398539 (0.398599 / 0.398479); t43: val 0.400947, last feeds 0.39939 (0.399257 / 0.399523)"
TAG=u$TAG $PY research_claude/lastfeed_eval.py u${TAG}_s42_h${TAG}w3 u${TAG}_s42_h${TAG}w6 u${TAG}_t43_h${TAG}w3 u${TAG}_t43_h${TAG}w6 > logs/lastfeed_u$TAG.log 2>&1
grep -h '"corr"' logs/lastfeed_u$TAG.log | cut -c1-400 >> $L
say DONE
