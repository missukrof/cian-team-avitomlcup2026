#!/bin/bash
# 05.11: seed103 c4 against the new best (public 0.38662 = N + seed108 c2 lo x1 + seed103 c3 lo x2); all val, fwd_select, v11_cold.
cd ~/avito_claude
L=logs/c4eval.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say start
N="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1"
A="ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1"
C3="ftval_sslc3_lo_s0:2,ftval_sslc3_lo_s1:2"; C3h="ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1"
C4="ftval_s103c4_lo_s0:2,ftval_s103c4_lo_s1:2"; C4h="ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1"
declare -A C=( [nb]="$N,$A,$C3" [nb_c4rep]="$N,$A,$C4" [nb_c3c4]="$N,$A,$C3h,$C4h" [nb_add_c4]="$N,$A,$C3,$C4h" [nb_a2_c3c4]="$N,ftval_n3ac2_lo_s0:2,ftval_n3ac2_lo_s1:2,$C3h,$C4h" )
args=()
for k in nb nb_c4rep nb_c3c4 nb_add_c4 nb_a2_c3c4; do
  python3 blend.py --runs "${C[$k]}" > logs/c4eval_$k.log 2>&1
  say "all_val $k $(grep -o '"val_all": [0-9.]*' logs/c4eval_$k.log | tail -1)"
  args+=("$k=${C[$k]}")
done
python3 fwd_select.py "${args[@]}" > logs/c4eval_fwd.log 2>&1; say "fwd rc=$?"
python3 v11_cold.py "${args[@]}" > logs/c4eval_v11.log 2>&1; say "v11 rc=$?"
say DONE
