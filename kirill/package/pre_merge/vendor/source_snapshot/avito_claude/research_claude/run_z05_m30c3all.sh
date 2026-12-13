cd ~/avito_claude
C='{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}'
ADD_RUNS=",ftval_m30c3_lo_s0:1,ftval_m30c3_lo_s1:1,ftval_m30c3_lo_s2:1,ftval_m30c3_lo_s3:1,ftval_m30c3_lr2_s0:1,ftval_m30c3_lr2_s1:1,ftval_m30c3_ep2_s0:1,ftval_m30c3_ep2_s1:1" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3all8w1 > logs/z05_m30c3all8w1.log 2>&1
ADD_RUNS=",ftval_m30c3_lo_s0:0.75,ftval_m30c3_lo_s1:0.75,ftval_m30c3_lo_s2:0.75,ftval_m30c3_lo_s3:0.75,ftval_m30c3_lr2_s0:0.75,ftval_m30c3_lr2_s1:0.75,ftval_m30c3_ep2_s0:0.75,ftval_m30c3_ep2_s1:0.75" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3all8w075 > logs/z05_m30c3all8w075.log 2>&1
ADD_RUNS=",ftval_m30c3_lo_s0:1.5,ftval_m30c3_lo_s1:1.5,ftval_m30c3_lo_s2:1.5,ftval_m30c3_lo_s3:1.5,ftval_m30c3_lr2_s0:1.5,ftval_m30c3_lr2_s1:1.5,ftval_m30c3_ep2_s0:1.5,ftval_m30c3_ep2_s1:1.5" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3all8w15 > logs/z05_m30c3all8w15.log 2>&1
echo DONE > logs/z05_m30c3all_done.log
