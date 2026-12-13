cd ~/avito_claude
C='{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}'
ADD_RUNS=",ftval_m30c3_lo_s0:1,ftval_m30c3_lo_s1:1,ftval_m30c3_lo_s2:1,ftval_m30c3_lo_s3:1,ftval_m30c3_lr2_s0:1,ftval_m30c3_lr2_s1:1,ftval_m30c3_ep2_s0:1,ftval_m30c3_ep2_s1:1,ftval_m32c2_lo_s0:1,ftval_m32c2_lo_s1:1" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" all8_m32c2x1 > logs/all8_m32c2x1.log 2>&1
ADD_RUNS=",ftval_m30c3_lo_s0:1,ftval_m30c3_lo_s1:1,ftval_m30c3_lo_s2:1,ftval_m30c3_lo_s3:1,ftval_m30c3_lr2_s0:1,ftval_m30c3_lr2_s1:1,ftval_m30c3_ep2_s0:1,ftval_m30c3_ep2_s1:1,ftval_m32c2_lo_s0:2,ftval_m32c2_lo_s1:2" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" all8_m32c2x2 > logs/all8_m32c2x2.log 2>&1
echo DONE > logs/all8_m32c2_done.log
