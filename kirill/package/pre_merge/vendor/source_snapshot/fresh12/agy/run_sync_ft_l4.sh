#!/bin/bash
set -e
cd work/fresh12_1126/ranker || exit 1
export AVITO_PATHS=work/fresh12_1126/agy/fresh_k3c3_sync/paths.toml
export PYTHONPATH=$PWD/code
CHECKPOINTS=work/fresh12_1126/ranker/artifacts/runs/checkpoints
OUT_PREDS=work/fresh12_1126/agy/fresh_k3c3_sync/runs/predictions

echo "=== SYNC FT L4 START $(TZ=Europe/Moscow date) ==="

echo "=== STAGE 1: PPOOL5_F on fresh_k3c3_sync (5 models) ==="
for M in p_noenc_s951 p_noenc_s952 p4_noenc_s993 p4_noenc_s994 p5_noenc_s1001; do
  if [ ! -f "$OUT_PREDS/nn_${M}_n2cpv3s3_test.npy" ]; then
    echo "--- FT sync ${M} $(TZ=Europe/Moscow date) ---"
    OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 \
      env/bin/python -u l4/hv_l4.py code/scripts/07_finetune.py \
        --checkpoint "$CHECKPOINTS/${M}.pt" --member "$M"
  fi
done
echo "=== STAGE 1 PPOOL5_F SYNC DONE $(TZ=Europe/Moscow date) ==="

echo "=== STAGE 2: FULL_VIEW G13+2 on fresh_k3c3_sync (10 models) ==="
for M in s_noenc_s951 s_noenc_s952 s_noenc_s953 s_noenc_s954 s_noenc_s955 s2_noenc_s971 s2_noenc_s972 s3_noenc_s981 s3_noenc_s982 s4_noenc_s991; do
  if [ ! -f "$OUT_PREDS/nn_${M}_n2cpv3s3_test.npy" ]; then
    echo "--- FT sync ${M} $(TZ=Europe/Moscow date) ---"
    OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 \
      env/bin/python -u l4/hv_l4.py code/scripts/07_finetune.py \
        --checkpoint "$CHECKPOINTS/${M}.pt" --member "$M"
  fi
done
echo "=== STAGE 2 FULL_VIEW SYNC DONE $(TZ=Europe/Moscow date) ==="

echo "=== STAGE 3: AUTO-RESUME p5_noenc_s1002+ (run_night_l4.sh) $(TZ=Europe/Moscow date) ==="
bash work/fresh12_1126/agy/run_night_l4.sh
