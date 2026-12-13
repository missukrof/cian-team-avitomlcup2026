#!/bin/bash
# 06.11: текущий лучший бленд (l4_m17c3x2_best) против добавок seed124 c1 и seed128 c2; лог logs/blend_m24.log
cd ~/avito_claude
L=logs/blend_m24.log
until [ -f runs/ftval_m24c1_lo_s1/test_scores.npy ]; do sleep 20; done
B="ftval_lagc2_s0:1,ftval_lagc2_s1:1,ftval_t4c4_s0:1,ftval_t4c4_s1:1,ftval_n3ac2_lo_s0:1,ftval_n3ac2_lo_s1:1,ftval_sslc3_lo_s0:1,ftval_sslc3_lo_s1:1,ftval_s103c4_lo_s0:1,ftval_s103c4_lo_s1:1,ftval_m17c3_lo_s0:2,ftval_m17c3_lo_s1:2"
M24="ftval_m24c1_lo_s0:1,ftval_m24c1_lo_s1:1"; M24b="ftval_m24c1_lo_s0:2,ftval_m24c1_lo_s1:2"; M28="ftval_m28c2_lo_s0:1,ftval_m28c2_lo_s1:1"
for k in best:$B add24:$B,$M24 add24x2:$B,$M24b add24_28:$B,$M24,$M28; do
  n=${k%%:*}; r=${k#*:}
  python3 blend.py --runs "$r" > logs/blend_m24_$n.log 2>&1
  echo "$n $(grep -o '"val_all": [0-9.]*\|"val_early": [0-9.]*\|"val_late": [0-9.]*' logs/blend_m24_$n.log | tail -3 | paste -sd' ' -)" >> $L
done
echo DONE >> $L
