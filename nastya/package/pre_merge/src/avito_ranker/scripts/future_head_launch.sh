#!/bin/bash
set -u
ROOT=work/hack/future_head_2026-11-18
export PYTHONPATH=$ROOT/avito-ranker
export POLARS_MAX_THREADS=4
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TORCH_THREADS=1
cd "$ROOT"
exec work/hack/e4_2026-11-18/.venv/bin/python -u scripts/future_head_server.py pipeline \
  --root "$ROOT" \
  --train work/hack/files/competition/train \
  --test work/hack/files/competition/test \
  --epochs 2 --build-jobs 2 --train-jobs 12 --new-rate 16 --old-rate 10
