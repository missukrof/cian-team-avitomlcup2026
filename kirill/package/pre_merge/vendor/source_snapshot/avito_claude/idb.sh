#!/bin/bash
# Same-item attention bias (Codex 04.11): adaptation 6000 steps from main_t4c4 c1 as adapt6k_o, bias zero at start
# (overnight_t4i.py), fine-tune 2 seeds (finetune_t4i.py), against ftval_adapt6k_o_s0/s1 0.38592/0.38563. Runs after codex_h.sh.
# log logs/idb.log, stop: touch logs/idb.STOP
cd ~/avito_claude
L=logs/idb.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
until grep -q DONE logs/codex_h.log 2>/dev/null; do [ -f logs/idb.STOP ] && { say STOP; exit 0; }; sleep 60; done
RUN=adapt6k_i
say "train $RUN"
python3 overnight_t4i.py --run $RUN --init runs/main_t4c4/snapshots/c1/model.pt --resume --cycles 1 --cycle-steps 6000 --warmup 300 --peak 3e-5 --seed 47 \
  --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
say "train $RUN rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-200)"
python3 -c "import torch;print('id_bias', torch.load('runs/$RUN/snapshots/c1/model.pt',weights_only=False)['state_dict']['id_bias'].float().round(decimals=3).tolist())" >> $L 2>&1
for k in 0 1; do
  [ -f logs/idb.STOP ] && { say STOP; exit 0; }
  python3 finetune_t4i.py --src $RUN/snapshots/c1 --run ftval_${RUN}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_${RUN}_s$k.log 2>&1
  say "finetune $RUN s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_${RUN}_s$k.log | tail -1)"
done
say DONE
