#!/bin/bash
# 05.11: seed108 c3 weight variants around rep_c3 (N + seed108 c2 + seed108 c3 x2) on all val, fwd_select, v11_cold. log logs/c3b_eval.log
cd ~/avito_claude
L=logs/c3b_eval.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
N="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1"
A="ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1"
P2="ftval_n3ac3_lo_s0:2,ftval_n3ac3_lo_s1:2"
H="ftval_sslc3_lo_s0:0.5,ftval_sslc3_lo_s1:0.5,ftval_s103c4_lo_s0:0.5,ftval_s103c4_lo_s1:0.5"
F="ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1"
declare -A C=( [rep_c3]="$N,$A,$P2" [rep_c3_h103]="$N,$A,$P2,$H" [rep_c3_f103]="$N,$A,$P2,$F" [p2_f103]="$N,$P2,$F" [p3_a]="$N,$A,ftval_n3ac3_lo_s0:3,ftval_n3ac3_lo_s1:3,$F" )
args=()
for k in rep_c3 rep_c3_h103 rep_c3_f103 p2_f103 p3_a; do
  python3 blend.py --runs "${C[$k]}" > logs/c3b_$k.log 2>&1
  say "all_val $k $(grep -o '"val_all": [0-9.]*' logs/c3b_$k.log | tail -1)"
  args+=("$k=${C[$k]}")
done
python3 fwd_select.py "${args[@]}" > logs/c3b_fwd.log 2>&1; python3 v11_cold.py "${args[@]}" > logs/c3b_v11.log 2>&1
say DONE
