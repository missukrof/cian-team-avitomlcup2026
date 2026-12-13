cd ~/avito_claude
ADD_RUNS=",fut2full_m30c3_s0:1,fut2full_m30c3_s1:1,fut2mix_m30c3_s0:1,fut2mix_m30c3_s1:1,fut2half_m30c3_s0:1,fut2half_m30c3_s1:1" /opt/conda/bin/python research_claude/sub_leak_r.py '{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}' fC_full6 > logs/fC_full6.log 2>&1
ADD_RUNS=",hm_fut2full_m30c3_s0:1,hm_fut2full_m30c3_s1:1,hm_fut2mix_m30c3_s0:1,hm_fut2mix_m30c3_s1:1,hm_fut2half_m30c3_s0:1,hm_fut2half_m30c3_s1:1" /opt/conda/bin/python research_claude/sub_leak_r.py '{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}' fC_hm6 > logs/fC_hm6.log 2>&1
echo DONE > logs/fC_done.log
