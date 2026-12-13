#!/usr/bin/env bash
source "$(dirname "$0")/_common.sh"
C=configs/v1_full_neg40.yaml; A=artifacts_v1_full_neg40; OUT=artifacts_nn_full_neg40
SRC_A=artifacts_v1_full; SRC_NN=artifacts_nn_full
mkdir -p "$A" "$OUT"
df -h . | tail -1 | awk '{print "free disk: " $4}'

for s in val test; do
  if [ -f "$A/features_$s.parquet" ]; then echo "[$(ts)] features_$s: exists, kept"
  elif [ -f "$SRC_A/features_$s.parquet" ]; then ln -sf "$(pwd)/$SRC_A/features_$s.parquet" "$A/features_$s.parquet"
  else step feat_$s $AR --config $C build-features --split $s --workers 16 || exit 1; fi
done

train_store_kept() { [ ! -d "$A/features_train_sample.parts" ] && npz_ok "$OUT/feeds_train.npz" && [ -f "$OUT/quantile_edges.npz" ]; }
if train_store_kept; then
  echo "[$(ts)] feeds_train: built earlier from features that were dropped -> kept"
elif [ ! -d "$A/features_train_sample.parts" ]; then
  step feat_train $AR --config $C build-features --split train --workers 16 || exit 1
fi

rm -f "$OUT"/*.tmp.npz
need_free_gb "${NEG40_MIN_FREE_GB:-28}" || exit 1
for s in train val test; do
  if [ "$s" = train ] && train_store_kept; then continue; fi
  step feeds_$s $AR --config $C nn-feeds --split $s --from-artifacts $A || exit 1
  if [ "$s" = train ] && [ "${NEG40_DROP_TRAIN_FEATURES:-0}" = 1 ] && npz_ok "$OUT/feeds_train.npz"; then
    rm -rf "$A/features_train_sample.parts"
    df -h . | tail -1 | awk -v t="$(ts)" '{print "[" t "] train features dropped (NEG40_DROP_TRAIN_FEATURES=1): free disk " $4}'
  fi
done

for s in train val test; do
  if .venv/bin/python -I -c "
import sys, numpy as np
a = np.load('$OUT/feeds_$s.npz')['feed_id']; b = np.load('$SRC_NN/feeds_$s.npz')['feed_id']
sys.exit(0 if np.array_equal(a, b) else 1)" 2>/dev/null && [ -f "$SRC_NN/hist_$s.npz" ]; then
    ln -sf "$(pwd)/$SRC_NN/hist_$s.npz" "$OUT/hist_$s.npz"; ln -sf "$(pwd)/$SRC_NN/hist_$s.json" "$OUT/hist_$s.json"
    echo "[$(ts)] hist_$s: same feeds as $SRC_NN -> linked"
  else
    step hist_$s $AR --config $C nn-hist --split $s --from-artifacts $A || exit 1
  fi
done

if [ "${NEG40_TRAIN:-1}" = 1 ]; then
  step train $AR --config $C nn-train --label NN_BNEG40_ep4 --history --epochs 4 $NEG40_TRAIN_ARGS
  scripts/pack_results.sh neg40 $(cd "$OUT" && ls NN_BNEG40_ep4_*_val.parquet 2>/dev/null | sed 's/_val.parquet$//')
fi
echo "[$(ts)] neg40 done"
