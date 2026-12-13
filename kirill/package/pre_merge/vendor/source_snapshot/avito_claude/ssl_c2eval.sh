#!/bin/bash
# after ssl_lo.sh fine-tunes SSL c2 (lr 1e-5): blends on all val (with future correction) and on V11 feeds (v11_cold.py)
# log logs/ssl_c2eval.log, stop: touch logs/ssl_c2eval.STOP
cd ~/avito_claude
L=logs/ssl_c2eval.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
say start
while [ ! -f runs/ftval_sslc2_lo_s1/test_scores.npy ] || [ ! -f runs/ftval_sslc2_s1/test_scores.npy ]; do
  [ -f logs/ssl_c2eval.STOP ] && { say STOP; exit 0; }
  sleep 60
done
N="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1"
B="$N,seed102_lag/snapshots/c3:2"; AO="ftval_adapt6k_o_s0:1,ftval_adapt6k_o_s1:1"
LO="ftval_sslc2_lo_s0:1,ftval_sslc2_lo_s1:1"; HI="ftval_sslc2_s0:1,ftval_sslc2_s1:1"
declare -A C=( [ao2]="$B,$AO" [rep_lo]="$N,$LO" [rep_lo2]="$N,ftval_sslc2_lo_s0:2,ftval_sslc2_lo_s1:2" [add_lo]="$B,$LO"
  [add_lo_ao]="$B,$AO,$LO" [rep_lo_ao]="$N,$AO,$LO" [rep_hilo]="$N,$LO,$HI" [add_hilo]="$B,$LO,$HI" )
args=()
for k in "${!C[@]}"; do
  python3 blend.py --runs "${C[$k]}" > logs/c2eval_$k.log 2>&1
  say "all_val $k $(grep -o '"val_all": [0-9.]*' logs/c2eval_$k.log | tail -1)"
  args+=("$k=${C[$k]}")
done
python3 v11_cold.py "${args[@]}" > logs/c2eval_v11.log 2>&1
say "v11_cold rc=$?"
say DONE
