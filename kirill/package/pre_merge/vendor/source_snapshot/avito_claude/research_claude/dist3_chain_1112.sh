#!/bin/bash
# 12.11 claude: distillation for the K3 lines (research_claude/dist_train3_k3.py, the recipe of dist_chain3.sh of 07.11: clean teacher, alpha 0.2,
# 300000 fresh train feeds). Teacher = raw snapshots c3 of lines 147, 149, 145, 143 (no val fine-tune). Students = snapshots c3 of lines 147 and 149.
# Then the usual fine-tune with future features (research_fable2/k3_ft_fut2_c0.py, seeds 0-2), to compare finetuned_oof with fut2full_m47c3_s0..2 and
# fut2full_m49c3_s0..2. Optional WAIT_FILE. Log logs/dist3_chain_1112.log. Approved by Kirill 12.11 14:3x MSK.
cd ~/avito_claude; PY=/opt/conda/bin/python; L=logs/dist3_chain_1112.log; N=${N_FEEDS:-300000}
say() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
A=seed147_d512L10_preM60L64_cmlm2_k3past/snapshots/c3; B=seed149_d512L10_preM60L64_cmlm2_k3past/snapshots/c3
C=seed145_d512L10_preM60L64_cmlm/snapshots/c3; D=seed143_d640L10_preM60L64_cmlm/snapshots/c3
T=${TEACHERS:-$A,$B,$C,$D}
[ -n "$WAIT_FILE" ] && until [ -f "$WAIT_FILE" ]; do sleep 20; done
until [ -f work/tmp/avito_claude/RESTORED ]; do sleep 30; done
say "start, teachers $T, feeds $N"
for t in $(echo $T | tr ',' ' '); do
  ( $PY research_claude/dist_train3_k3.py --cache-teacher $t --n-feeds $N > logs/dist3_teach_$(echo $t | cut -d_ -f1)_n$N.log 2>&1; say "teacher $t rc=$?" ) &
done; wait
st() {  # name src
  [ -f runs/$1/model.pt ] || $PY research_claude/dist_train3_k3.py --src $2 --run $1 --alpha 0.2 --teachers $T --n-feeds $N > logs/$1.log 2>&1
  say "$1 distill rc=$? $(grep -h 'student before\|student after' logs/$1.log | grep -o '"val_all": [0-9.]*' | tr '\n' ' ')"
}
S7=${TAG:-dist3}_m47_a02_n$((N / 1000)); S9=${TAG:-dist3}_m49_a02_n$((N / 1000))
st $S7 $A & st $S9 $B & wait
ft() { r=fut2full_$1_s$2; [ -f runs/$r/test_scores.npy ] || $PY research_fable2/k3_ft_fut2_c0.py --src $1 --run $r --seed $2 --full-p 1.0 >> logs/$r.log 2>&1; say "$r rc=$? $(tail -c 400 logs/$r.log | grep -o '"finetuned_oof": {[^}]*' | grep -o '"val_all": [0-9.]*')"; }
[ -n "$NO_FT" ] && { say "DONE (no fine-tune)"; exit 0; }
ft $S7 0 & ft $S7 1 & ft $S7 2 & wait
ft $S9 0 & ft $S9 1 & ft $S9 2 & wait
for m in 47 49; do for s in 0 1 2; do say "control fut2full_m${m}c3_s$s $(grep -o '"finetuned_oof": {[^}]*' runs/fut2full_m${m}c3_s$s/result.json | tr -d '\n' | grep -o '"val_all": [0-9.]*')"; done; done
say DONE
