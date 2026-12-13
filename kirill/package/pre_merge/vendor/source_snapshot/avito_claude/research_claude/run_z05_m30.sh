cd ~/avito_claude
C='{"ver": "leak4", "avg_with": "leak3", "k": 0.05, "ext": true, "z_eps": 0.05}'
for v in "x1|,ftval_m30c2_lo_s0:1,ftval_m30c2_lo_s1:1" "x2|,ftval_m30c2_lo_s0:2,ftval_m30c2_lo_s1:2" "c2x2c1|,ftval_m30c2_lo_s0:2,ftval_m30c2_lo_s1:2,ftval_m30c1_lo_s0:1,ftval_m30c1_lo_s1:1"; do
  n=${v%%|*}; a=${v#*|}
  ADD_RUNS="$a" /opt/conda/bin/python research_claude/sub_leak_r.py "$C" z05_m30$n > logs/z05_m30$n.log 2>&1
  echo "$n $(grep -o '"val_corr": {[^}]*}' research_claude/subs/z05_m30$n.json)" >> logs/z05_m30.log
done
echo DONE >> logs/z05_m30.log
