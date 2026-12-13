#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40; E4=NN_BNEG40_ep4_b_hist; E6=NN_BNEG40_ep6_b_hist
grep -q '"relevance"' avito_ranker/nn/distill.py || { echo "old code: unzip the current avito-ranker-code.zip first"; exit 1; }
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  npz_ok "$OUT/$f.npz" || { echo "missing or broken $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
need_free_gb 4 || exit 1
MEMBERS=()
for s in ${E4}_ple_tower_pd0.3_aux0.5_s0 ${E4}_ple_tower_pd0.3_aux0.5_wa_s1 ${E4}_ple_tower_pd0.3_aux0.5_wa_s2 ${E6}_ple_tower_pd0.3_aux0.5_wa_s0 \
         ${E4}_tower_pd0.3_aux0.5_wa_s0 ${E4}_tower_pd0.3_aux0.5_wa_s1; do
  [ -f "$OUT/$s.pt" ] || { echo "missing $OUT/$s.pt: a №22 member"; exit 1; }
  MEMBERS+=(--model "$OUT/$s.pt")
done
step teacher_val $AR --config $C nn-teacher --name n22rel --target relevance "${MEMBERS[@]}" --split val || exit 1
.venv/bin/python -I - $C $OUT <<'PY' || { echo "teacher ensemble too weak on val: check the members / scoring before training students"; exit 1; }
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
t = np.load(out / "teacher_n22rel_val.npy")
b = ndcg_of(val, ib, t)[0]
print(f"  guard: teacher n22rel val-B {b:.5f} (needs >= 0.38400)")
pl.DataFrame({"feed_id": np.repeat(val.feed_id, np.diff(val.offsets)), "item_id": val.item_id, "score": t}).write_parquet(out / "teacher_n22rel_val.parquet")
sys.exit(0 if b >= 0.384 else 1)
PY
step teacher_train $AR --config $C nn-teacher --name n22rel --target relevance "${MEMBERS[@]}" --split train || exit 1
if [ "${DISTILL_STUDENTS:-1}" != 1 ]; then echo "[$(ts)] teacher n22rel ready (DISTILL_STUDENTS=0: students skipped)"; exit 0; fi
KD=(--history --epochs 4 --pos-mode tower --pos-dropout 0.3 --aux-weight 0.5 --teacher n22rel --kd-weight 0.5)
step kd_s1lin_s0 $AR --config $C nn-train --label NN_BNEG40_ep4 --seed 0 "${KD[@]}"
step kd_s1lin_s1 $AR --config $C nn-train --label NN_BNEG40_ep4 --seed 1 "${KD[@]}"
step kd_s1ple_s0 $AR --config $C nn-train --label NN_BNEG40_ep4 --seed 0 --num-emb ple "${KD[@]}"
V=tower_pd0.3_aux0.5_kd0.5_n22rel
scripts/pack_results.sh s1_distill ${E4}_${V}_s0 ${E4}_${V}_s1 ${E4}_ple_${V}_s0 teacher_n22rel
echo "[$(ts)] S1 distillation done"
