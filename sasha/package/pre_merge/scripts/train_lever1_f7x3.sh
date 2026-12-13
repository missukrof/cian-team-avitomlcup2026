#!/usr/bin/env bash
# ==============================================================================
# Pre-Merge Stage: F7L1x3 (Lever-1 4.7-minute / 0.7-epoch warm-start from saved F7e pre.pt)
# Exact CLI from pre_merge/configs/f7_lever1__l1_f7_s{213,215,216}_ep070/args.json:
#   2,172 steps (4.7 min per model on 1 GPU) starting from weights/pre_merge/f7e/*/pre.pt.
#   PRAND_PATH is produced by pre_merge/src/train_v7/mk_prand.py:
#     python pre_merge/src/train_v7/mk_prand.py <train_ord.npy> "$PRAND_PATH"
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$(cd "$ROOT/.." && pwd)"
PY="${PY:-python3}"
export CUP3_DATA="${CUP3_DATA:-$PKG/data/cup3}"
export CUP3_POP="${CUP3_POP:-$PKG/data/pop14}"
X2_EXT47_DIR="${CUP3_X2_EXT47:-$PKG/data/x2_ext_47}"
CF18_DIR="${CUP3_CF18:-$PKG/data/cf24}"
PRAND_PATH="${PRAND_PATH:-$PKG/data/p_random_fixed.npy}"
OUT_DIR="${OUT_DIR:-$ROOT/runs_pre_merge/runs_lever1}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$ROOT/src/prep:${PYTHONPATH:-}"
if [ ! -f "$X2_EXT47_DIR/train_x2_d1113.npy" ]; then
  CUP3_X2_EXT47="$X2_EXT47_DIR" "$PY" "$ROOT/src/prep/build_x2_ext47.py"
fi

for SPEC in \
  "l1_f7_s213_ep070:gemini_v6cf_priv_d320_s213:1107" \
  "l1_f7_s215_ep070:gemini_v6cf_priv_d320_s215:1108" \
  "l1_f7_s216_ep070:gemini_v6cf_priv_d320_e3_s216:1109"
do
  NAME="${SPEC%%:*}"; REST="${SPEC#*:}"; PARENT="${REST%%:*}"; SEED="${REST#*:}"
  CKPT="$PKG/weights/pre_merge/f7e/$PARENT/pre.pt"
  echo ">>> Warm-starting $NAME from $CKPT (seed=$SEED, ~4.7 min)"
  $PY "$ROOT/src/train/cup3_v6x_l1.py" \
    --name "$NAME" --stage x2 --ckpt "$CKPT" --out "$OUT_DIR" \
    --arch xdec --d 320 --heads 8 --le 2 --ld 4 --ff 4 --drop 0.0 --hcap 256 \
    --loss sm --bias 1 --xfeat 1 --cbias 2 --imlp 2 --lsim 4 --lsf 2 --tfeat 0 \
    --aux_w 5.0 --aux_kind list --aux_cat 5.0 --ssl_w 0.5 \
    --prand_path "$PRAND_PATH" --pop 14 --pop_drop 0.60 \
    --x2 47 --x2_dir "$X2_EXT47_DIR" --x2_drop 0.35 --cf 18 --cf_dir "$CF18_DIR" --cf_drop 0.25 \
    --x2_epochs 0.70 --x2_lr 1e-4 --x2_mult 3.0 --x2_warm 200 \
    --bs 256 --tok 110000 --wd 0.05 --ema 0.999 --eval_every 0 --data_dev cpu --seed "$SEED"
done

echo "F7L1x3 warm-start training complete (~14 min total)."
