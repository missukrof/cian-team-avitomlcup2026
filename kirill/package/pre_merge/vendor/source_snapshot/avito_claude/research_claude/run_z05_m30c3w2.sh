cd ~/avito_claude
C='{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}'
for w in 4 6; do ADD_RUNS=",ftval_m30c3_lo_s0:$w,ftval_m30c3_lo_s1:$w" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3x$w > logs/z05_m30c3x$w.log 2>&1; done
ADD_RUNS=",ftval_m30c3_lo_s0:3,ftval_m30c3_lo_s1:3,ftval_m30c2_lo_s0:1,ftval_m30c2_lo_s1:1" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3x3c2 > logs/z05_m30c3x3c2.log 2>&1
echo DONE > logs/z05_m30c3w2_done.log
