cd ~/avito_claude
A1=",ftval_m30c3_lo_s0:1,ftval_m30c3_lo_s1:1"; A2=",ftval_m30c3_lo_s0:2,ftval_m30c3_lo_s1:2"; A3=",ftval_m30c3_lo_s0:3,ftval_m30c3_lo_s1:3"
C='{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}'
C8='{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.08}'
ADD_RUNS="$A2" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3x2 > logs/z05_m30c3x2.log 2>&1
ADD_RUNS="$A3" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30c3x3 > logs/z05_m30c3x3.log 2>&1
ADD_RUNS="$A2" /opt/conda/bin/python research_claude/sub_leak_r.py "$C8" z08_m30c3x2 > logs/z08_m30c3x2.log 2>&1
echo DONE > logs/z05_m30c3w_done.log
