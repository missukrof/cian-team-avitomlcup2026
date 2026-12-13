#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; E4=NN_BNEG40_ep4_b_hist; E6=NN_BNEG40_ep6_b_hist
STAGES="${GPU_NEXT_STAGES:-EF}"
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run the dataset stage first"; exit 1; }
done
$AR --config $C nn-train --help | grep -q -- "--cat-weight" || { echo "nn-train has no --cat-weight: unpack the current code first"; exit 1; }
need_free_gb 4 || exit 1
S1=(--history --epochs 4 --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --ema-decay 0.9995)

if [[ "$STAGES" == *E* ]]; then
  [ -f "$OUT/teacher_n22rel_train.npy" ] || { echo "no teacher n22rel on train: run stage B first"; exit 1; }
  for w in 0.3 1.0; do
    step "cat$w" $AR --config $C nn-train --label NN_BNEG40t4_ep4 --seed 0 --num-emb ple "${S1[@]}" --teacher n22rel --kd-weight 0.5 --cat-weight $w
  done
  V=b_hist_ple_tower_pd0.3_aux0.5_kd0.5_n22rel
  scripts/pack_results.sh l4_cat NN_BNEG40t4_ep4_${V}_cat0.3_wa_s0 NN_BNEG40t4_ep4_${V}_cat1_wa_s0
  echo "[$(ts)] stage E (within-category loss) done"
fi

if [[ "$STAGES" == *F* ]]; then
  KDV=tower_pd0.3_aux0.5_kd0.5_n22rel
  MEMBERS=()
  for s in ${E4}_ple_${KDV}_s0 ${E4}_${KDV}_s0 ${E4}_${KDV}_s1 ${E4}_ple_${KDV}_s1 ${E4}_ple_${KDV}_s2 ${E6}_ple_${KDV}_s0; do
    [ -f "$OUT/$s.pt" ] || { echo "missing $OUT/$s.pt: a first-generation student (the three of №25 are uploaded from the laptop)"; exit 1; }
    MEMBERS+=(--model "$OUT/$s.pt")
  done
  step teacher_k6_val $AR --config $C nn-teacher --name k6rel --target relevance "${MEMBERS[@]}" --split val || exit 1
  .venv/bin/python -I - $C $OUT <<'PY' || { echo "teacher k6rel too weak on val: check the members / scoring before training students"; exit 1; }
import sys
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, polars as pl
from avito_ranker.config import load_config
from avito_ranker.experiments import split_val
from avito_ranker.nn.feeds import FeedStore
from avito_ranker.nn.ranker import ndcg_of
cfg, out = load_config(Path(sys.argv[1])), Path(sys.argv[2])
val = FeedStore.load(out / "feeds_val.npz")
_, _, vb = split_val(pl.DataFrame({"feed_id": val.feed_id, "day": val.day}), cfg.validation)
ib = np.flatnonzero(np.isin(val.feed_id, vb["feed_id"].to_numpy()))
t = np.load(out / "teacher_k6rel_val.npy")
b = ndcg_of(val, ib, t)[0]
print(f"  guard: teacher k6rel val-B {b:.5f} (needs >= 0.38600)")
pl.DataFrame({"feed_id": np.repeat(val.feed_id, np.diff(val.offsets)), "item_id": val.item_id, "score": t}).write_parquet(out / "teacher_k6rel_val.parquet")
sys.exit(0 if b >= 0.386 else 1)
PY
  step teacher_k6_train $AR --config $C nn-teacher --name k6rel --target relevance "${MEMBERS[@]}" --split train || exit 1
  step g2_ple_s0 $AR --config $C nn-train --label NN_BNEG40t4g2_ep4 --seed 0 --num-emb ple "${S1[@]}" --teacher k6rel --kd-weight 0.5
  step g2_ple_s1 $AR --config $C nn-train --label NN_BNEG40t4g2_ep4 --seed 1 --num-emb ple "${S1[@]}" --teacher k6rel --kd-weight 0.5
  step g2_lin_s0 $AR --config $C nn-train --label NN_BNEG40t4g2_ep4 --seed 0 "${S1[@]}" --teacher k6rel --kd-weight 0.5
  G=tower_pd0.3_aux0.5_kd0.5_k6rel_wa
  scripts/pack_results.sh l4_gen2 NN_BNEG40t4g2_ep4_b_hist_ple_${G}_s0 NN_BNEG40t4g2_ep4_b_hist_ple_${G}_s1 NN_BNEG40t4g2_ep4_b_hist_${G}_s0 teacher_k6rel
  echo "[$(ts)] stage F (second generation) done"
fi
