cd ~/avito_claude; L=research_improve/ftfrac.log; echo "$(date -u +%T) start" >> $L
for M in m36c3:seed136_preM60L64/snapshots/c3 m42c2:seed142_d640L10_preM60L64/snapshots/c2; do T=${M%%:*}; S=${M#*:}
  for F in 0.25 0.5 0.75; do FT=$(echo $F | sed 's/0\.//'); for K in 0 1; do R=ftfrac_${T}_f0${FT}_s$K
    if [ -f runs/$R/result.json ]; then echo "$(date -u +%T) $R exists" >> $L; continue; fi
    /opt/conda/bin/python research_improve/ft_frac.py --src $S --run $R --frac $F --seed $K --lr 1e-5 --epochs 1 > research_improve/$R.log 2>&1
    echo "$(date -u +%T) $R rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' research_improve/$R.log | tail -1)" >> $L
  done; done; done
echo "$(date -u +%T) DONE" >> $L
