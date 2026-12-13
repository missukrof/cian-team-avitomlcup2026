#!/bin/bash
set -e
cd work/fresh12_1126/ranker || exit 1
export AVITO_PATHS=work/fresh12_1126/agy/paths_agy.toml
export PYTHONPATH=$PWD/code
CHECKPOINTS=artifacts/runs/checkpoints
TEACHERS=artifacts/teachers
AGY=work/fresh12_1126/agy
SYNC_PREDS="$AGY/fresh_k3c3_sync/runs/predictions"

echo "=== NIGHT L4 START $(TZ=Europe/Moscow date) ==="

# Stage 3: Train popularity_light_noenc gen5 students from div16 (resumable every 10 min via hv_resume)
for SEED in 1001 1002 1003 1004; do
  MEMBER="p5_noenc_s${SEED}"
  if [ ! -f "$CHECKPOINTS/${MEMBER}.pt" ]; then
    echo "=== STAGE 3: TRAIN ${MEMBER} $(TZ=Europe/Moscow date) ==="
    OMP_NUM_THREADS=10 NUMBA_NUM_THREADS=10 POLARS_MAX_THREADS=10 \
      env/bin/python l4/hv_l4.py code/scripts/04_train_member.py \
        "$AGY/student_plight_div16_noenc.toml" --seed "$SEED" --member "$MEMBER"
    echo "=== TRAIN ${MEMBER} DONE $(TZ=Europe/Moscow date) ==="
  fi
  if [ ! -f "$SYNC_PREDS/nn_${MEMBER}_n2cpv3s3_test.npy" ]; then
    echo "=== FT sync ${MEMBER} on fresh_k3c3_sync $(TZ=Europe/Moscow date) ==="
    AVITO_PATHS="$AGY/fresh_k3c3_sync/paths.toml" \
      OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 \
      env/bin/python l4/hv_l4.py code/scripts/07_finetune.py \
        --checkpoint "$CHECKPOINTS/${MEMBER}.pt" --member "$MEMBER"
    echo "=== FT sync ${MEMBER} DONE $(TZ=Europe/Moscow date) ==="
  fi
done

echo "=== NIGHT L4 ALL DONE $(TZ=Europe/Moscow date) ==="
