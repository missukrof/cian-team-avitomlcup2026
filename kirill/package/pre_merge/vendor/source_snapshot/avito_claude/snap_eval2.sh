#!/bin/bash
# snap_eval.sh RUN TAG CYCLES...: for each snapshot cC of runs/RUN wait, fine-tune on val (finetune_t4v10.py, lr 1e-5, seeds 0, 1)
# as ftval_TAGc${C}_lo_s0/s1, then blends against the current best (N + seed108 c2 + seed103 c3/c4 halves) on all val, forward (fwd_select.py)
# and on V11 feeds (v11_cold.py). log logs/snap_TAG.log, stop: touch logs/snap_TAG.STOP
cd ~/avito_claude
RUN=$1; TAG=$2; shift 2
L=logs/snap_$TAG.log
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
N="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1"
C2="ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1"; C3="ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1"
BEST="$N,$C2,$C3"
for c in "$@"; do
  while [ ! -f runs/$RUN/snapshots/c$c/test_scores.npy ]; do
    [ -f logs/snap_$TAG.STOP ] && { say STOP; exit 0; }
    pgrep -f "overnight[23]*p*.py --run $RUN " > /dev/null || { sleep 120; [ -f runs/$RUN/snapshots/c$c/test_scores.npy ] || { say "no c$c and no training"; exit 1; }; }
    sleep 60
  done
  say "snapshot c$c $(grep -h '"snapshot"' runs/$RUN/train.jsonl | grep "\"cycle\": $c," | grep -o '"val_all": [0-9.]*')"
  for k in 0 1; do
    r=ftval_${TAG}c${c}_lo_s$k
    [ -f runs/$r/test_scores.npy ] || python3 finetune_t4v10.py --src $RUN/snapshots/c$c --run $r --lr 1e-5 --epochs 1 --seed $k >> logs/$r.log 2>&1
    say "$r $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$r.log | tail -1)"
  done
  P="ftval_${TAG}c${c}_lo_s0:1,ftval_${TAG}c${c}_lo_s1:1"; P2="ftval_${TAG}c${c}_lo_s0:2,ftval_${TAG}c${c}_lo_s1:2"
  declare -A C=( [best]="$BEST" [best_add1]="$BEST,$P" [best_add2]="$BEST,$P2" [rep_c2]="$N,$P,$C3" [rep_c3]="$N,$C2,$P2" [only]="$N,$P2" )
  args=()
  for k in "${!C[@]}"; do
    python3 blend.py --runs "${C[$k]}" > logs/snap_${TAG}c${c}_$k.log 2>&1
    say "c$c all_val $k $(grep -o '"val_all": [0-9.]*' logs/snap_${TAG}c${c}_$k.log | tail -1)"
    args+=("$k=${C[$k]}")
  done
  python3 fwd_select.py "${args[@]}" > logs/snap_${TAG}c${c}_fwd.log 2>&1
  python3 v11_cold.py "${args[@]}" > logs/snap_${TAG}c${c}_v11.log 2>&1
  say "c$c fwd+v11 done"
  unset C
done
say DONE
