#!/usr/bin/env bash
# ==============================================================================
# Pre-Merge Stage: Train all 7 V7N3 (Net2 arch=v8) models (nW1, nW1x, nX1, nW4, nB2, nB3, nL11)
# Exact 1:1 reproduction of pre_merge/configs/v7n3_nn_*/args.json
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$(cd "$ROOT/.." && pwd)"
PY="${PY:-python3}"

export CUP7_DATA="${CUP7_DATA:-$PKG/data/cup7/data}"
export CUP7_EMB="${CUP7_EMB:-$PKG/data/cup7/emb}"
export CUP7_CF="${CUP7_CF:-$PKG/data/cup7/cf}"
export CUP7_FXN="${CUP7_FXN:-$PKG/data/cup7/fx}"
export CUP7_IS="${CUP7_IS:-$PKG/data/cup7/istat}"
export CUP7_HS="${CUP7_HS:-$PKG/data/cup7/hstat}"
export CUP7_A5="${CUP7_A5:-$PKG/data/cup7/auxf5}"
if [ ! -f "$CUP7_A5/train_a5c.npy" ]; then
  "$PY" "$ROOT/src/train_v7/feat_auxf5.py"
fi
OUT_DIR="${OUT_DIR:-$ROOT/runs_pre_merge/runs_v7n3}"
mkdir -p "$OUT_DIR"

TAB_STORE="mmap"
if "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  TAB_STORE="cuda"
fi

COMMON="--out $OUT_DIR --arch v8 --ffn 2 --simproj 4 --istat 1 --fxn 1 --cf 1 --hstat 1 \
  --nuis 0 --aux_ord 1.0 --ord_tau 10.0 --ord_skipclk 1 --aux_f5 0.5 --cnt_drop 0.45 \
  --ls 0.1 --wd 0.01 --lr 1e-3 --warm 300 --lr_floor 0.1 --ema 0.9996 \
  --tok 16384 --maxb 256 --hmax 256 --eval_every 15000 --store mmap --tab_store $TAB_STORE --amp fp16"

$PY "$ROOT/src/train_v7/nn_v7b.py" --tag nW1  --d 192 --heads 6 --nh 2 --nc 2 --sp_x 0 --epochs 5.0 --seed 701 $COMMON
$PY "$ROOT/src/train_v7/nn_v7b.py" --tag nW1x --d 192 --heads 6 --nh 2 --nc 2 --sp_x 1 --epochs 5.0 --seed 701 $COMMON
$PY "$ROOT/src/train_v7/nn_v7b.py" --tag nX1  --d 192 --heads 6 --nh 2 --nc 2 --sp_x 0 --epochs 5.0 --seed 703 $COMMON
$PY "$ROOT/src/train_v7/nn_v7b.py" --tag nW4  --d 192 --heads 6 --nh 2 --nc 2 --sp_x 1 --epochs 5.0 --seed 704 $COMMON
$PY "$ROOT/src/train_v7/nn_v7b.py" --tag nB2  --d 256 --heads 8 --nh 2 --nc 3 --sp_x 1 --epochs 5.0 --seed 707 $COMMON
$PY "$ROOT/src/train_v7/nn_v7b.py" --tag nB3  --d 256 --heads 8 --nh 2 --nc 3 --sp_x 0 --epochs 5.0 --seed 705 $COMMON
$PY "$ROOT/src/train_v7/nn_v7b.py" --tag nL11 --d 192 --heads 6 --nh 2 --nc 2 --sp_x 0 --epochs 8.0 --seed 710 $COMMON

echo "All 7 V7N3 models trained."
