cd ~/avito_claude; L=research_improve/ftfrac.log; echo "$(date -u +%T) controls f100 start" >> $L
for M in m36c3:seed136_preM60L64/snapshots/c3 m42c2:seed142_d640L10_preM60L64/snapshots/c2; do T=${M%%:*}; S=${M#*:}
  for K in 0 1; do R=ftfrac_${T}_f100_s$K
    [ -f runs/$R/result.json ] && continue
    /opt/conda/bin/python research_improve/ft_frac.py --src $S --run $R --frac 1.0 --seed $K --lr 1e-5 --epochs 1 > research_improve/$R.log 2>&1
    echo "$(date -u +%T) $R rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' research_improve/$R.log | tail -1)" >> $L
  done; done
echo "$(date -u +%T) DONE2" >> $L
