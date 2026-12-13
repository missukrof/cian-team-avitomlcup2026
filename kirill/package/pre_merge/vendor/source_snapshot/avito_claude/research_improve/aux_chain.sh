cd ~/avito_claude; L=research_improve/aux.log; echo "$(date -u +%T) start" >> $L
COMMON="--cycles 1 --cycle-steps 6000 --eval-every 3000 --train-stats c_stats_lag.npy --local-only --workers 4 --amp bf16 --compile-layers --seed 7 --nce 0.3 --mlm 0.3 --span 0.5 --ssl-extra val,test --ssl-every 4 --cut 0 --d 384 --layers 6"
/opt/conda/bin/python research_improve/cl_overnight3p_aux.py --run probe_aux_ctrl $COMMON --pos-aux 0 > research_improve/probe_aux_ctrl.log 2>&1 &
P1=$!
/opt/conda/bin/python research_improve/cl_overnight3p_aux.py --run probe_aux_a03 $COMMON --pos-aux 0.3 > research_improve/probe_aux_a03.log 2>&1 &
P2=$!
wait $P1; echo "$(date -u +%T) ctrl rc=$?" >> $L; wait $P2; echo "$(date -u +%T) a03 rc=$?" >> $L
echo "$(date -u +%T) DONE" >> $L
