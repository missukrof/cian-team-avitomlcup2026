#!/usr/bin/env bash
# ==============================================================================
# Pre-Merge Stage: Train all 7 F7e models (s201, s202, s203, s213, s214, s215, s216)
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$(cd "$ROOT/.." && pwd)"
PY="${PY:-python3}"

export CUP3_DATA="${CUP3_DATA:-$PKG/data/cup3}"
export CUP3_POP="${CUP3_POP:-$PKG/data/pop14}"
X2_DIR="${CUP3_X2:-$PKG/data/x2_37}"
CF18_DIR="${CUP3_CF18:-$PKG/data/cf18}"
OUT="${OUT_DIR:-$ROOT/runs_pre_merge/runs_f7e}"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src/prep:${PYTHONPATH:-}"

COMMON="--stage pre --out $OUT --arch xdec --heads 8 --le 2 --ld 4 --ff 4 --drop 0.0 --hcap 256 --loss sm \
  --bias 1 --xfeat 1 --cbias 2 --imlp 2 --lsim 4 --lsf 2 --aux_w 5.0 --aux_cat 5.0 --ssl_w 0.5 \
  --pop 6 --x2 37 --x2_dir $X2_DIR --cf 18 --cf_dir $CF18_DIR \
  --bs 256 --tok 100000 --wd 0.05 --warm 1000 --ema 0.9996 \
  --train_feeds 3000000 --hold 150000 --hold_lo 3000000 --eval_every 12000 --data_dev cpu --fp16 1"

$PY "$ROOT/src/train/cup3_v6k_cf.py" --name gemini_v6cf_cb2_s201         --d 256 --pop_drop 0.45 --x2_drop 0.25 --cf_drop 0.15 --epochs 4 --lr 5e-4   --seed 201 $COMMON
$PY "$ROOT/src/train/cup3_v6k_cf.py" --name gemini_v6cf_priv_s202        --d 256 --pop_drop 0.60 --x2_drop 0.35 --cf_drop 0.25 --epochs 4 --lr 5e-4   --seed 202 $COMMON
$PY "$ROOT/src/train/cup3_v6k_cf.py" --name gemini_v6cf_cb2_s203         --d 256 --pop_drop 0.45 --x2_drop 0.25 --cf_drop 0.15 --epochs 4 --lr 5e-4   --seed 203 $COMMON
$PY "$ROOT/src/train/cup3_v6k_cf.py" --name gemini_v6cf_priv_d320_s213   --d 320 --pop_drop 0.60 --x2_drop 0.35 --cf_drop 0.25 --epochs 4 --lr 4.5e-4 --seed 213 $COMMON
$PY "$ROOT/src/train/cup3_v6k_cf.py" --name gemini_v6cf_priv_s214        --d 256 --pop_drop 0.60 --x2_drop 0.35 --cf_drop 0.25 --epochs 4 --lr 5e-4   --seed 214 $COMMON
$PY "$ROOT/src/train/cup3_v6k_cf.py" --name gemini_v6cf_priv_d320_s215   --d 320 --pop_drop 0.60 --x2_drop 0.35 --cf_drop 0.25 --epochs 4 --lr 4.5e-4 --seed 215 $COMMON
$PY "$ROOT/src/train/cup3_v6k_cf.py" --name gemini_v6cf_priv_d320_e3_s216 --d 320 --pop_drop 0.60 --x2_drop 0.35 --cf_drop 0.25 --epochs 3 --lr 4.5e-4 --seed 216 $COMMON

echo "All 7 F7e models trained."
