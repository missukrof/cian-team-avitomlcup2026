cd ~/avito_claude; L=research_claude/xp_chain.log; echo "$(date -u +%T) start" >> $L
COMMON="--cycles 1 --cycle-steps 6000 --eval-every 3000 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --compile-layers --seed 7 --nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0 --d 384 --layers 6"
CL="--nclust 1024 --clust-path research_claude/xp_cent1024.npy"
for r in xp_ctrl xp_posdrop035 xp_posdrop1 xp_negonly xp_rcr xp_clust1024 xp_gnorm; do
  if [ -e runs/$r ] || [ -e research_claude/$r.log ]; then echo "$(date -u +%T) EXISTS $r, stop" >> $L; exit 1; fi
done
pair() { # name1 args1 name2 args2
  /opt/conda/bin/python research_claude/xp_overnight3p.py --run $1 $COMMON $2 > research_claude/$1.log 2>&1 & P1=$!
  if [ -n "$3" ]; then /opt/conda/bin/python research_claude/xp_overnight3p.py --run $3 $COMMON $4 > research_claude/$3.log 2>&1 & P2=$!; fi
  wait $P1; echo "$(date -u +%T) $1 rc=$?" >> $L
  if [ -n "$3" ]; then wait $P2; echo "$(date -u +%T) $3 rc=$?" >> $L; fi
}
pair xp_ctrl "" xp_posdrop035 "--posdrop 0.35"
pair xp_posdrop1 "--posdrop 1" xp_negonly "--lossv negonly"
pair xp_rcr "--lossv rcr" xp_clust1024 "$CL"
pair xp_gnorm "--gnorm"
echo "$(date -u +%T) DONE" >> $L
