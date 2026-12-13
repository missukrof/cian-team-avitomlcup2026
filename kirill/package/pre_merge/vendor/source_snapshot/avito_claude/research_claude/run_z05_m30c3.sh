cd ~/avito_claude
while [ ! -f runs/ftval_m30c3_lo_s1/test_scores.npy ]; do sleep 20; done
C='{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}'
ADD_RUNS=",ftval_m30c3_lo_s0:1,ftval_m30c3_lo_s1:1" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3x1 > logs/z05_m30c3x1.log 2>&1
ADD_RUNS=",ftval_m30c3_lo_s0:1,ftval_m30c3_lo_s1:1,ftval_m30c2_lo_s0:1,ftval_m30c2_lo_s1:1" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3c2 > logs/z05_m30c3c2.log 2>&1
echo DONE > logs/z05_m30c3_done.log
