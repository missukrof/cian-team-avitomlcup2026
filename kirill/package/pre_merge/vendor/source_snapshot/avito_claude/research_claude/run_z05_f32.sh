cd ~/avito_claude
C='{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}'
RUN_PREFIX=f32_ /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_f32 > logs/z05_f32.log 2>&1
RUN_PREFIX=f16_ /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_f16 > logs/z05_f16.log 2>&1
ADD_RUNS=",f32_lagc2_s0:1,f32_lagc2_s1:1,f32_t4c4_s0:1,f32_t4c4_s1:1,f32_n3ac2_lo_s0:1,f32_n3ac2_lo_s1:1,f32_sslc3_lo_s0:1,f32_sslc3_lo_s1:1,f32_s103c4_lo_s0:1,f32_s103c4_lo_s1:1,f32_m17c3_lo_s0:2,f32_m17c3_lo_s1:2,f32_m24c2_lo_s0:2,f32_m24c2_lo_s1:2,f32_m28c3_lo_s0:1,f32_m28c3_lo_s1:1" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_origf32 > logs/z05_origf32.log 2>&1
echo DONE > logs/z05_f32_done.log
