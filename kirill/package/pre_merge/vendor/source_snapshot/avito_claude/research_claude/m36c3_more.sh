cd ~/avito_claude
# 06.11: после снимка c3 seed136_preM60L64 - ещё 6 дообучений на val (сиды 2-7), как для seed130 c3 (8 дообучений дали +0.0002 к смеси)
until [ -f runs/ftval_m36c3_lo_s1/test_scores.npy ]; do sleep 120; [ -f logs/snap_m36.STOP ] && exit 0; done
for k in 2 3 4 5; do
  r=ftval_m36c3_lo_s$k
  [ -f runs/$r/test_scores.npy ] || /opt/conda/bin/python finetune_t4v10.py --src seed136_preM60L64/snapshots/c3 --run $r --lr 1e-05 --epochs 1 --seed $k >> logs/$r.log 2>&1
  echo "$(date -u +%H:%M:%S) $r $?" >> logs/m36c3_more.log
done
echo DONE >> logs/m36c3_more.log
