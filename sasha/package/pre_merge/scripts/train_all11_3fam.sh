#!/usr/bin/env bash
# ==============================================================================
# Pre-Merge Stage: Train ALL11_3FAM (11 models across 3 architectures, 0% team features)
#   1. PairEdge-V4 (PE6: s1601, s1603, s1604, s1605, s1606, s1607) -> cup3_v6x_pe.py
#   2. ConvUNet-DCN (CUNET3: s1901, s1902, s1904)                  -> cup3_v6x_cunet.py
#   3. ParetoFlow (PARETO2: s2002, s2005)                          -> cup3_v6x_pareto.py
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$(cd "$ROOT/.." && pwd)"
PY="${PY:-python3}"
export CUP3_DATA="${CUP3_DATA:-$PKG/data/cup3}"
export CUP3_POP="${CUP3_POP:-$PKG/data/pop14}"
X2_DIR="${CUP3_X2:-$PKG/data/x2_37}"
CF24_DIR="${CUP3_CF24:-$PKG/data/cf24}"
CF18_DIR="${CUP3_CF18:-$PKG/data/cf18}"
OUT_DIR="${OUT_DIR:-$ROOT/runs_pre_merge}"

mkdir -p "$OUT_DIR"/{runs_pe,runs_cunet,runs_pareto}
export PYTHONPATH="$ROOT/src/prep:${PYTHONPATH:-}"

COMMON="--stage pre --heads 8 --le 2 --ff 4 --drop 0.0 --hcap 256 \
  --bias 1 --xfeat 1 --imlp 2 --lsim 4 --lsf 2 \
  --pop 6 --pop_drop 0.6 --x2 37 --x2_dir $X2_DIR --x2_drop 0.35 \
  --aux_w 5.0 --aux_kind list --aux_tau 10.0 --aux_cat 5.0 --aux_ctau 3.0 \
  --ssl_w 0.5 --ssl_vt 8 --ssl_bs 256 --ssl_rate 0.15 \
  --bs 256 --lr 4.5e-4 --wd 0.05 --warm 1000 --ema 0.9996 \
  --train_lo 0 --eval_every 13000 --data_dev cpu --threads 8"

echo "=== [1/3] Training PairEdge-V4 (PE6: 6 models) ==="
$PY "$ROOT/src/train/cup3_v6x_pe.py" --name pe_v4_d320_all315_pop6_cf24_s1601 \
  --out "$OUT_DIR/runs_pe" --arch xdec --cbias 3 --d 320 --ld 4 --had 0 --epochs 3.5 --tok 110000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 1601 $COMMON

$PY "$ROOT/src/train/cup3_v6x_pe.py" --name pe_v4_d384_all315_pop6_cf24_had_s1603 \
  --out "$OUT_DIR/runs_pe" --arch xdec --cbias 3 --d 384 --ld 4 --had 1 --epochs 3.5 --tok 110000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 1603 $COMMON

$PY "$ROOT/src/train/cup3_v6x_pe.py" --name pe_v4_d320_all315_pop6_cf24_s1604 \
  --out "$OUT_DIR/runs_pe" --arch xdec --cbias 3 --d 320 --ld 4 --had 0 --epochs 3.5 --tok 110000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 1604 $COMMON

$PY "$ROOT/src/train/cup3_v6x_pe.py" --name pe_v4_d320_all315_pop6_cf24_ep3_s1605 \
  --out "$OUT_DIR/runs_pe" --arch xdec --cbias 3 --d 320 --ld 4 --had 0 --epochs 3.0 --tok 110000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 1605 $COMMON

$PY "$ROOT/src/train/cup3_v6x_pe.py" --name pe_v4_d384_all315_pop6_cf24_ep3_s1606 \
  --out "$OUT_DIR/runs_pe" --arch xdec --cbias 3 --d 384 --ld 4 --had 1 --epochs 3.0 --tok 100000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 1606 $COMMON

$PY "$ROOT/src/train/cup3_v6x_pe.py" --name pe_v4_ld5_d320_all315_pop6_cf24_ep3_s1607 \
  --out "$OUT_DIR/runs_pe" --arch xdec --cbias 3 --d 320 --ld 5 --had 0 --epochs 3.0 --tok 100000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 1607 $COMMON

echo "=== [2/3] Training ConvUNet-DCN (CUNET3: 3 models) ==="
$PY "$ROOT/src/train/cup3_v6x_cunet.py" --name cunet_dcn_d320_all315_pop6_cf24_s1901 \
  --out "$OUT_DIR/runs_cunet" --arch cunet --d 320 --ld 4 --had 0 --epochs 3.5 --tok 110000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 1901 $COMMON

$PY "$ROOT/src/train/cup3_v6x_cunet.py" --name cunet_dcn_d384_all315_pop6_cf24_had_s1902 \
  --out "$OUT_DIR/runs_cunet" --arch cunet --d 384 --ld 4 --had 1 --epochs 3.5 --tok 110000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 1902 $COMMON

$PY "$ROOT/src/train/cup3_v6x_cunet.py" --name cunet_dcn_d256_all315_pop6_cf18_had_s1904 \
  --out "$OUT_DIR/runs_cunet" --arch cunet --d 256 --ld 4 --had 1 --epochs 3.5 --tok 110000 --cf 18 --cf_dir "$CF18_DIR" --cf_drop 0.25 --seed 1904 $COMMON

echo "=== [3/3] Training ParetoFlow (PARETO2: 2 models) ==="
$PY "$ROOT/src/train/cup3_v6x_pareto.py" --name pareto_d384_all315_pop6_cf24_had_s2002 \
  --out "$OUT_DIR/runs_pareto" --arch pareto --d 384 --ld 4 --had 1 --epochs 3.5 --tok 110000 --cf 24 --cf_dir "$CF24_DIR" --cf_drop 0.25 --seed 2002 $COMMON

$PY "$ROOT/src/train/cup3_v6x_pareto.py" --name pareto_d256_all315_pop6_cf18_ep3_s2005 \
  --out "$OUT_DIR/runs_pareto" --arch pareto --d 256 --ld 4 --had 0 --epochs 3.0 --tok 110000 --cf 18 --cf_dir "$CF18_DIR" --cf_drop 0.25 --seed 2005 $COMMON

echo "ALL11_3FAM training complete."
