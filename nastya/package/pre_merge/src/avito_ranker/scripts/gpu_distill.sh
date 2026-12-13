#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; OUT=artifacts_nn_full_neg40
for f in feeds_train feeds_val feeds_test hist_train hist_val hist_test; do
  [ -e "$OUT/$f.npz" ] || { echo "missing $OUT/$f.npz: run scripts/gpu_neg40.sh first"; exit 1; }
done
declare -A EXPECT_VAL_B=([NN_BNEG40_ep4_b_hist_ple_s0]=0.38285 [NN_BNEG40_ep4_b_hist_ple_s1]=0.38232 [NN_BNEG40_ep4_b_hist_ple_s2]=0.38202
                         [NN_BNEG40_ep6_b_hist_ple_s0]=0.38477 [NN_BNEG40_ep4_b_hist_s0]=0.38018)
MEMBERS=()
for stem in "${!EXPECT_VAL_B[@]}"; do
  [ -f "$OUT/$stem.pt" ] || { echo "missing $OUT/$stem.pt: copy the teacher checkpoints from the laptop"; exit 1; }
  MEMBERS+=(--model "$OUT/$stem.pt")
done

step teacher_val $AR --config $C nn-teacher --name t5 "${MEMBERS[@]}" --split val || exit 1
CHECK=""; for stem in "${!EXPECT_VAL_B[@]}"; do CHECK+="$stem=${EXPECT_VAL_B[$stem]} "; done
.venv/bin/python -I - $C $OUT $CHECK <<'PY' || { echo "teacher members do not reproduce their val-B on these stores: stop"; exit 1; }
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
bad = 0
for item in sys.argv[3:]:
    stem, want = item.split("=")
    got = ndcg_of(val, ib, np.load(out / "teacher_cache" / f"{stem}_val.npy"))[0]
    ok = abs(got - float(want)) <= 0.0015
    bad += not ok
    print(f"  guard {stem}: val-B {got:.5f} (original {float(want):.5f}) {'ok' if ok else 'MISMATCH'}")
sys.exit(1 if bad else 0)
PY
step teacher_train $AR --config $C nn-teacher --name t5 "${MEMBERS[@]}" --split train || exit 1
KD=(--teacher t5 --kd-weight 0.5)
step kd_ple_ep6 $AR --config $C nn-train --label NN_BNEG40_ep6 --history --epochs 6 --num-emb ple "${KD[@]}"
step kd_ple_ep4 $AR --config $C nn-train --label NN_BNEG40_ep4 --history --epochs 4 --num-emb ple "${KD[@]}"
scripts/pack_results.sh distill NN_BNEG40_ep6_b_hist_ple_kd0.5_t5_s0 NN_BNEG40_ep4_b_hist_ple_kd0.5_t5_s0
echo "[$(ts)] distill done"
