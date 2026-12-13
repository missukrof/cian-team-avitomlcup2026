#!/bin/bash
# SSL c3 (seed103_ssl): blends on all val (future correction), on V11 feeds (v11_cold.py) and forward in time (fwd_select.py, late 30% val)
cd ~/avito_claude
L=logs/c3eval.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
say start
N="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1"
B="$N,seed102_lag/snapshots/c3:2"
C2L="ftval_sslc2_lo_s0:1,ftval_sslc2_lo_s1:1"; C3L="ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1"; C3H="ftval_sslc3_s0:1,ftval_sslc3_s1:1"
declare -A C=( [sub_c2]="$N,$C2L" [rep_c3lo]="$N,$C3L" [rep_c3hilo]="$N,$C3L,$C3H" [rep_c2c3lo]="$N,$C2L,$C3L"
  [rep_c3lo2]="$N,ftval_sslc3_lo_s0:2,ftval_sslc3_lo_s1:2" [rep_c2c3lo2]="$N,ftval_sslc2_lo_s0:1,ftval_sslc2_lo_s1:1,ftval_sslc3_lo_s0:2,ftval_sslc3_lo_s1:2"
  [add_c3lo]="$B,$C3L" )
args=()
for k in "${!C[@]}"; do
  python3 blend.py --runs "${C[$k]}" > logs/c3eval_$k.log 2>&1
  say "all_val $k $(grep -o '"val_all": [0-9.]*' logs/c3eval_$k.log | tail -1)"
  args+=("$k=${C[$k]}")
done
python3 fwd_select.py "${args[@]}" > logs/c3eval_fwd.log 2>&1
say "fwd rc=$?"
python3 v11_cold.py "${args[@]}" > logs/c3eval_v11.log 2>&1
say "v11_cold rc=$?"
say DONE
