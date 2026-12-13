cd ~/avito_claude; L=research_improve/soup.log; echo "$(date -u +%T) start" >> $L
for M in m42:seed142_d640L10_preM60L64 m40:seed140_d640L8_preM60L64 m41:seed141_d512L10_preM60L64; do T=${M%%:*}; R=${M#*:}
  O=soup_${T}c23
  [ -f runs/$O/result.json ] || /opt/conda/bin/python research_improve/soup.py --run $R --cycles c2,c3 --out $O > research_improve/$O.log 2>&1
  echo "$(date -u +%T) $O rc=$? $(grep -o '"soup": {"val_all": [0-9.]*' research_improve/$O.log | tail -1)" >> $L
  for K in 0 1; do F=ftval_${O}_lo_s$K
    [ -f runs/$F/test_scores.npy ] || /opt/conda/bin/python finetune_t4v10.py --src $O --run $F --lr 1e-5 --epochs 1 --seed $K > research_improve/$F.log 2>&1
    echo "$(date -u +%T) $F rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' research_improve/$F.log | tail -1)" >> $L
  done
done
echo "$(date -u +%T) DONE" >> $L
