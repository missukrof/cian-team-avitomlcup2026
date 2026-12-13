#!/bin/bash
# 06.11: текущий лучший бленд против добавок seed124 c2; лог logs/blend_m24c2.log
cd ~/avito_claude
L=logs/blend_m24c2.log
until [ -f runs/ftval_m24c2_lo_s1/test_scores.npy ]; do sleep 20; done
B="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"
M24="ftval_m24c1_lo_s0:1,ftval_m24c1_lo_s1:1"; M24b="ftval_m24c1_lo_s0:2,ftval_m24c1_lo_s1:2"; M28="ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1"; M28b="ftval_m28c3_lo_s0:2,ftval_m28c3_lo_s1:2"; M17="ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"; B0=${B%,ftval_m17c3*}
C2="ftval_m24c2_lo_s0:1,ftval_m24c2_lo_s1:1"; C2b="ftval_m24c2_lo_s0:2,ftval_m24c2_lo_s1:2"
for k in add24c2:$B,$C2 add24c2x2:$B,$C2b add24c2_c1:$B,$C2,$M24 add24c2_28:$B,$C2,$M28; do
  n=${k%%:*}; r=${k#*:}
  python3 blend.py --runs "$r" > logs/blend_m24c2_$n.log 2>&1
  echo "$n $(grep -o '"val_all": [0-9.]*\|"val_early": [0-9.]*\|"val_late": [0-9.]*' logs/blend_m24c2_$n.log | tail -3 | paste -sd' ' -)" >> $L
done
echo DONE >> $L
