#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="${WORKSPACE_ROOT:-.}"
CODE_DIR="${CODE_DIR:-$WORKSPACE_ROOT/code}"
export PYTHONPATH="$CODE_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PY:-python3}"
LOGDIR="${LOGDIR:-$WORKSPACE_ROOT/runs/wave2a_logs}"
mkdir -p "$LOGDIR"

echo "=== WAVE 2A (FULL 3.15M x 3.0 ep) START $(TZ=Europe/Moscow date '+%d.%m %H:%M:%S MSK') ==="

# GPU 0: PE5 (xdec cbias=4 d=384 had=1) + f5w_4d + CF18 + pop6 (0.60), 0% ab23/X2/CIR
CUDA_VISIBLE_DEVICES=0 "$PY" -u "$CODE_DIR/train_pe5_f5w.py" \
  --name w2a_g0_pe5_d384_f5cfpop_s6001 \
  --arch xdec --d 384 --heads 8 --le 2 --ld 4 --cbias 4 --had 1 \
  --use_f5w 1 --f5_drop 0.25 --cf 18 --cf_drop 0.25 --pop 6 --pop_drop 0.60 \
  --cir_neg_w 1.0 \
  --aux_w 5.0 --aux_cat 5.0 --ssl_w 0.5 --ssl_every 2 \
  --train_feeds 0 --epochs 3.0 --lr 4.5e-4 --wd 0.05 --warm 1000 --ema 0.9996 \
  --bs 256 --tok 60000 --m2_budget 2200000 \
  --seed 6001 --threads 4 --workers 3 --compile 1 \
  > "$LOGDIR/g0.log" 2>&1 &
PID0=$!

# GPU 1: Joint-V2 (joint d=384 le+ld=6 had=1) + f5w_4d + CF18 + pop6 (0.60), 0% ab23/X2
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$CODE_DIR/train_pe5_f5w.py" \
  --name w2a_g1_j2_d384_f5cfpop_s6001 \
  --arch joint --d 384 --heads 8 --le 2 --ld 4 --cbias 0 --had 1 \
  --use_f5w 1 --f5_drop 0.25 --cf 18 --cf_drop 0.25 --pop 6 --pop_drop 0.60 \
  --cir_neg_w 1.0 \
  --aux_w 5.0 --aux_cat 5.0 --ssl_w 0.5 --ssl_every 2 \
  --train_feeds 0 --epochs 3.0 --lr 4.5e-4 --wd 0.05 --warm 1000 --ema 0.9996 \
  --bs 256 --tok 64000 --m2_budget 4000000 \
  --seed 6001 --threads 4 --workers 3 --compile 1 \
  > "$LOGDIR/g1.log" 2>&1 &
PID1=$!

# GPU 2: PairGraph-2D V3.3 (d=320) + f5w_4d + CF18 + pop6 (0.60) + CIR (w=0.35, m=3), 0% ab23/X2/PRISM
CUDA_VISIBLE_DEVICES=2 "$PY" -u "$CODE_DIR/train_night_5090.py" \
  --name w2a_g2_pg_d320_f5cfpop_cir35_s6001 \
  --arch cross_pg2d_prism --d-model 320 --n-heads 8 --n-hist-layers 2 --n-cand-layers 4 \
  --use-f5w 1 --use-cf18 1 --use-pop6 1 --pop-drop 0.60 \
  --sync-leak-drop 0.25 --cf-drop 0.25 \
  --cir-neg-w 0.35 --cir-margin 3 \
  --aux-pos-w 5.0 --aux-cat-w 5.0 --ssl-w 0.5 --ssl-every 2 \
  --train-feeds 0 --epochs 3.0 --lr 4.5e-4 --wd 0.05 --warmup 1000 --ema 0.9996 \
  --max-cands 24576 --max-feeds 256 --tok-budget 88000 --m2-budget 4000000 \
  --seed 6001 --workers 3 --compile 1 \
  > "$LOGDIR/g2.log" 2>&1 &
PID2=$!

# GPU 3: PE5 (xdec cbias=4 d=384 had=1) + f5w_4d + CF18 + pop6 (0.60) + CIR (w=0.35, m=3), seed=6002
CUDA_VISIBLE_DEVICES=3 "$PY" -u "$CODE_DIR/train_pe5_f5w.py" \
  --name w2a_g3_pe5_d384_f5cfpop_cir35_s6002 \
  --arch xdec --d 384 --heads 8 --le 2 --ld 4 --cbias 4 --had 1 \
  --use_f5w 1 --f5_drop 0.25 --cf 18 --cf_drop 0.25 --pop 6 --pop_drop 0.60 \
  --cir_neg_w 0.35 --cir_margin 3 \
  --aux_w 5.0 --aux_cat 5.0 --ssl_w 0.5 --ssl_every 2 \
  --train_feeds 0 --epochs 3.0 --lr 4.5e-4 --wd 0.05 --warm 1000 --ema 0.9996 \
  --bs 256 --tok 60000 --m2_budget 2200000 \
  --seed 6002 --threads 4 --workers 3 --compile 1 \
  > "$LOGDIR/g3.log" 2>&1 &
PID3=$!

echo "PIDS: g0=$PID0 g1=$PID1 g2=$PID2 g3=$PID3"
FAIL=0
wait "$PID0" || FAIL=$((FAIL+1))
wait "$PID1" || FAIL=$((FAIL+1))
wait "$PID2" || FAIL=$((FAIL+1))
wait "$PID3" || FAIL=$((FAIL+1))
echo "=== WAVE 2A DONE $(TZ=Europe/Moscow date '+%d.%m %H:%M:%S MSK') FAIL=$FAIL ==="
exit "$FAIL"
