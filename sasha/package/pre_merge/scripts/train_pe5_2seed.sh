#!/usr/bin/env bash
# ==============================================================================
# Pre-Merge Stage: Train PairEdge-V5 2-Seed Bridge Block (PE5_2seed: s1701, s1702)
# Trained purely on Sasha's pre-merge features (pop6 + X2(37) + CF24),
# with cbias=4, PLR=8, LSF=4, etsim=1, ld=5 -> cup3_v6x_pe5.py
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$(cd "$ROOT/.." && pwd)"
PY="${PY:-python3}"
export CUP3_DATA="${CUP3_DATA:-$PKG/data/cup3}"
export CUP3_POP="${CUP3_POP:-$PKG/data/pop14}"
X2_DIR="${CUP3_X2:-$PKG/data/x2_37}"
CF24_DIR="${CUP3_CF24:-$PKG/data/cf24}"
OUT_DIR="${OUT_DIR:-$ROOT/runs_pre_merge/runs_pe5}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$ROOT/src/prep:${PYTHONPATH:-}"

COMMON="--stage pre --out $OUT_DIR --arch xdec --heads 8 --le 2 --ld 5 --ff 4 --drop 0.0 --hcap 256 \
  --bias 1 --cbias 4 --xfeat 1 --imlp 2 --lsim 4 --lsf 4 --etsim 1 --plr 8 --plr_sigma 0.3 \
  --pop 6 --pop_drop 0.6 --x2 37 --x2_dir $X2_DIR --x2_drop 0.35 --cf 24 --cf_dir $CF24_DIR --cf_drop 0.25 \
  --aux_w 5.0 --aux_kind list --aux_tau 10.0 --aux_cat 5.0 --aux_ctau 3.0 \
  --ssl_w 0.5 --ssl_vt 8 --ssl_bs 256 --ssl_rate 0.15 \
  --epochs 3.0 --bs 160 --tok 55000 --lr 4.5e-4 --wd 0.05 --warm 1000 --ema 0.9996 \
  --train_lo 0 --eval_every 13000 --data_dev cpu --threads 8"

$PY "$ROOT/src/train/cup3_v6x_pe5.py" --name pe_v5_cb4_ld5_plr8_lsf4_etsim_d320_ep3_s1701 --d 320 --seed 1701 $COMMON
$PY "$ROOT/src/train/cup3_v6x_pe5.py" --name pe_v5_cb4_ld5_plr8_lsf4_etsim_d384_ep3_s1702 --d 384 --seed 1702 $COMMON

echo "PE5_2seed training complete."
