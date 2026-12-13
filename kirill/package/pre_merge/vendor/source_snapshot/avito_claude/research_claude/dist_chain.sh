#!/bin/bash
# 07.11: distillation chain. Cutoff fixed before the run: distilled line after val fine-tune (finetuned_oof val_all) >= control + 0.001 and >= 0.3926.
cd ~/avito_claude
L=logs/dist_chain.log
echo "$(date -u +%H:%M:%S) start" >> $L
cat work/tmp/avito_claude/packed/train/*.npy > /dev/null; cat ~/avito_jupyter_bundle/work/data/competition/train/item_embeddings/data.memmap > /dev/null
echo "$(date -u +%H:%M:%S) cache warm" >> $L
for A in 0.5 1.0 0.2; do
  R=dist_m36_a${A/./}
  [ -f runs/$R/model.pt ] || /opt/conda/bin/python research_claude/dist_train.py --src seed136_preM60L64/snapshots/c3 --run $R --alpha $A >> logs/$R.log 2>&1
  echo "$(date -u +%H:%M:%S) $R distill rc=$?" >> $L
  [ -f runs/ftval_$R/test_scores.npy ] || /opt/conda/bin/python finetune_t4v10.py --src $R --run ftval_$R --lr 1e-05 --epochs 1 --seed 0 >> logs/ftval_$R.log 2>&1
  echo "$(date -u +%H:%M:%S) ftval_$R rc=$? $(grep -o '"finetuned_oof": {[^}]*}' runs/ftval_$R/result.json 2>/dev/null | tr -d '\n')" >> $L
done
echo "$(date -u +%H:%M:%S) DONE" >> $L
