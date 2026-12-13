cd ~/avito_claude; L=research_claude/cmlm.log; echo "$(date -u +%T) start" >> $L
COMMON="--cycles 1 --cycle-steps 6000 --eval-every 3000 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --compile-layers --seed 7 --nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0 --d 384 --layers 6"
/opt/conda/bin/python research_claude/cl_overnight3p_cmlm.py --run probe_cmlm_c03 $COMMON --cmlm 0.3 > research_claude/probe_cmlm_c03.log 2>&1 &
P1=$!
/opt/conda/bin/python research_claude/cl_overnight3p_cmlm.py --run probe_cmlm_c10 $COMMON --cmlm 1.0 > research_claude/probe_cmlm_c10.log 2>&1 &
P2=$!
wait $P1; echo "$(date -u +%T) c03 rc=$?" >> $L; wait $P2; echo "$(date -u +%T) c10 rc=$?" >> $L
echo "$(date -u +%T) DONE" >> $L
