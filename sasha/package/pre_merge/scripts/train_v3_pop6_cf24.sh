#!/usr/bin/env bash
# ==============================================================================
# Pre-Merge Stage: Train V3_top3 pop6 + CF24 models (s801, s802, s803)
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$(cd "$ROOT/.." && pwd)"
PY="${PY:-python3}"

export CUP3_DATA="${CUP3_DATA:-$PKG/data/cup3}"
export CUP3_POP="${CUP3_POP:-$PKG/data/pop14}"
X2_DIR="${CUP3_X2:-$PKG/data/x2_37}"
CF24_DIR="${CUP3_CF24:-$PKG/data/cf24}"
OUT="${OUT_DIR:-$ROOT/runs_pre_merge/runs_v3_pop6_cf24}"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src/prep:${PYTHONPATH:-}"

run_v3() {
  local NAME="$1" D="$2" LD="$3" LR="$4" PD="$5" XD="$6" CD="$7" TFEAT="$8" SEED="$9"
  echo ">>> Training V3 model $NAME"
  $PY "$ROOT/src/train/cup3_v6k_cf_v2.py" \
    --name "$NAME" --stage pre --out "$OUT" \
    --arch xdec --d "$D" --heads 8 --le 2 --ld "$LD" --ff 4 --drop 0.0 \
    --hcap 256 --loss sm --bias 1 --xfeat 1 --cbias 2 --imlp 2 --lsim 4 --lsf 2 \
    --aux_w 5.0 --aux_cat 5.0 --ssl_w 0.5 --tfeat "$TFEAT" \
    --pop 6 --pop_drop "$PD" --x2 37 --x2_dir "$X2_DIR" --x2_drop "$XD" \
    --cf 24 --cf_dir "$CF24_DIR" --cf_drop "$CD" \
    --epochs 4 --bs 256 --tok 100000 --lr "$LR" --wd 0.05 --warm 1000 --ema 0.9996 \
    --train_feeds 3000000 --hold 150000 --hold_lo 3000000 --eval_every 12000 \
    --data_dev cpu --fp16 1 --seed "$SEED"
}

run_v3 "gemini_v3_d320_pop6_cf24_s801"       320 4 4.5e-4 0.60 0.35 0.25 0 801
run_v3 "gemini_v3_d384_pop6_cf24_s802"       384 4 4.0e-4 0.65 0.40 0.25 0 802
run_v3 "gemini_v3_d320_pop6_cf24_tfeat_s803" 320 4 4.5e-4 0.60 0.35 0.25 1 803

echo "All 3 V3_top3 models trained."
