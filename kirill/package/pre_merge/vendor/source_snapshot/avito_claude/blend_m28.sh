#!/bin/bash
# 06.11: текущий лучший бленд против добавок seed128 c3; лог logs/blend_m28.log
cd ~/avito_claude
L=logs/blend_m28.log
until [ -f runs/ftval_m28c3_lo_s1/test_scores.npy ]; do sleep 20; done
B="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"
M24="ftval_m24c1_lo_s0:1,ftval_m24c1_lo_s1:1"; M24b="ftval_m24c1_lo_s0:2,ftval_m24c1_lo_s1:2"; M28="ftval_m28c3_lo_s0:1,ftval_m28c3_lo_s1:1"; M28b="ftval_m28c3_lo_s0:2,ftval_m28c3_lo_s1:2"; M17="ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"; B0=${B%,ftval_m17c3*}
for k in add28:$B,$M28 add28x2:$B,$M28b add28_24:$B,$M28,$M24 rep17:$B0,$M28b add28x2_24:$B,$M28b,$M24; do
  n=${k%%:*}; r=${k#*:}
  python3 blend.py --runs "$r" > logs/blend_m28_$n.log 2>&1
  echo "$n $(grep -o '"val_all": [0-9.]*\|"val_early": [0-9.]*\|"val_late": [0-9.]*' logs/blend_m28_$n.log | tail -3 | paste -sd' ' -)" >> $L
done
echo DONE >> $L
