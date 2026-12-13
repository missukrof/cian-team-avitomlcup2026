cd ~/avito_claude; L=research_claude/xp2_chain.log; echo "$(date -u +%T) start, waiting for xp_chain DONE" >> $L
COMMON="--cycles 1 --cycle-steps 6000 --eval-every 3000 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --compile-layers --seed 7 --nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0 --d 384 --layers 6"
for r in xp_aldi xp_ccl; do
  if [ -e runs/$r ] || [ -e research_claude/$r.log ]; then echo "$(date -u +%T) EXISTS $r, stop" >> $L; exit 1; fi
done
until grep -q DONE research_claude/xp_chain.log 2>/dev/null; do sleep 60; done
/opt/conda/bin/python research_claude/xp2_overnight3p.py --run xp_aldi $COMMON --aldi 1.0 --aldi-p 0.5 > research_claude/xp_aldi.log 2>&1 & P1=$!
/opt/conda/bin/python research_claude/xp2_overnight3p.py --run xp_ccl $COMMON --ccl 0.1 --ccl-tau 0.1 --aldi-p 0.25 > research_claude/xp_ccl.log 2>&1 & P2=$!
wait $P1; echo "$(date -u +%T) xp_aldi rc=$?" >> $L; wait $P2; echo "$(date -u +%T) xp_ccl rc=$?" >> $L
echo "$(date -u +%T) DONE" >> $L
