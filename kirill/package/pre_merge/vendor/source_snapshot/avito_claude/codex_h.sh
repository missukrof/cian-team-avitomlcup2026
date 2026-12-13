#!/bin/bash
# Codex hypotheses 04.11. (A) now: fine-tune of the t4c4 source with an extra listwise loss inside each category (lam 0.5, 1.0),
# against ftval_t4c4_s0/s1 0.38625/0.38646. (B) after s102c4.sh: adaptation 6000 steps from main_t4c4 c1 with all occurrences of a
# masked history item hidden (overnight_t4g.py), same recipe as adapt6k_o, fine-tune 2 seeds, compare with ftval_adapt6k_o_s0/s1.
# log logs/codex_h.log, stop: touch logs/codex_h.STOP
cd ~/avito_claude
L=logs/codex_h.log
say() { echo "$(date +%H:%M:%S) $*" >> $L; }
SRC=$(python3 -c "import json;print(json.load(open('runs/ftval_t4c4_s0/result.json'))['args']['src'])")
say "A src=$SRC"
python3 - >> $L 2>&1 <<'PY'
import numpy as np, torch, train_nn_v9g as T
T.MLM_GROUP = True
sp = T.Split("val", True); rng = np.random.default_rng(0)
bt = {k: torch.from_numpy(v) for k, v in T.make_batch(sp, np.arange(64), 0, rng).items()}
hm, hit = bt["h_mask"], bt["h_item"]
mp = (torch.rand(hm.shape) < 0.15) & hm
same = (hit[:, :, None] == hit[:, None, :]) & (hit > 0)[:, :, None]
mg = (mp | (same & mp[:, None, :]).any(-1)) & hm
print("smoke masked share plain %.4f group %.4f; masked items still visible plain %.3f group %.3f" % (
    mp.sum() / hm.sum(), mg.sum() / hm.sum(),
    ((same & (~mp & hm)[:, None, :]).any(-1) & mp).sum() / mp.sum(), ((same & (~mg & hm)[:, None, :]).any(-1) & mg).sum() / mg.sum()))
PY
for LAM in 0.5 1.0; do
  [ -f logs/codex_h.STOP ] && { say STOP; exit 0; }
  R=ftval_t4c4_cat${LAM}_s0
  python3 finetune_t4w.py --src $SRC --run $R --lr 3e-5 --epochs 1 --seed 0 --lam-cat $LAM >> logs/$R.log 2>&1
  say "finetune $R rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/$R.log | tail -1)"
done
say "B wait for s102c4"
until grep -q DONE logs/s102c4.log 2>/dev/null; do [ -f logs/codex_h.STOP ] && { say STOP; exit 0; }; sleep 60; done
RUN=adapt6k_g
t=$(date +%s); for f in $(ls -S work/tmp/avito_claude/packed/train/*.npy | grep -vE '/c_stats_(lag|h)\.npy$'); do cat $f > /dev/null; done; say "warm $(( $(date +%s) - t ))s"
say "train $RUN"
python3 overnight_t4g.py --run $RUN --init runs/main_t4c4/snapshots/c1/model.pt --resume --cycles 1 --cycle-steps 6000 --warmup 300 --peak 3e-5 --seed 47 \
  --amp fp16 --local-only --workers 6 --micro 64 --accum 2 >> logs/$RUN.log 2>&1
say "train $RUN rc=$? $(grep -h '"snapshot"' runs/$RUN/train.jsonl | cut -c1-200)"
for k in 0 1; do
  [ -f logs/codex_h.STOP ] && { say STOP; exit 0; }
  python3 finetune_t4.py --src $RUN/snapshots/c1 --run ftval_${RUN}_s$k --lr 3e-5 --epochs 1 --seed $k >> logs/ftval_${RUN}_s$k.log 2>&1
  say "finetune $RUN s$k rc=$? $(grep -o '"finetuned_oof": {"val_all": [0-9.]*' logs/ftval_${RUN}_s$k.log | tail -1)"
done
say DONE
