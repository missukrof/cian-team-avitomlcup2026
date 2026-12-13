#!/usr/bin/env bash
# ==============================================================================
# Pre-Merge Stage: Train all 3 V2 d1113 warm-start models (pop14 + CF24 + X2(37))
# Warm-starts from packaged weights/pre_merge/f7e/*/pre.pt (or newly trained runs_f7e)
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG="$(cd "$ROOT/.." && pwd)"
PY="${PY:-python3}"

export CUP3_DATA="${CUP3_DATA:-$PKG/data/cup3}"
export CUP3_POP="${CUP3_POP:-$PKG/data/pop14}"
X2_DIR="${CUP3_X2:-$PKG/data/x2_37}"
CF24_DIR="${CUP3_CF24:-$PKG/data/cf24}"
OUT="${OUT_DIR:-$ROOT/runs_pre_merge/runs_v2}"
F7E_WEIGHTS="${F7E_WEIGHTS_DIR:-$PKG/weights/pre_merge/f7e}"
mkdir -p "$OUT"
export PYTHONPATH="$ROOT/src/prep:${PYTHONPATH:-}"

run_v2() {
  local NAME="$1" CKPT="$2" D="$3" PD="$4" XD="$5" CD="$6" SEED="$7"
  echo ">>> Training V2 model $NAME from $CKPT"
  $PY "$ROOT/src/train/cup3_v6k_cf_v2.py" \
    --name "$NAME" --stage x2 --ckpt "$CKPT" --out "$OUT" \
    --arch xdec --d "$D" --heads 8 --le 2 --ld 4 --ff 4 --drop 0.0 \
    --hcap 256 --loss sm --bias 1 --xfeat 1 --cbias 2 --imlp 2 --lsim 4 --lsf 2 \
    --aux_w 5.0 --aux_cat 5.0 --ssl_w 0.5 \
    --pop 14 --pop_drop "$PD" --x2 37 --x2_dir "$X2_DIR" --x2_drop "$XD" \
    --cf 24 --cf_dir "$CF24_DIR" --cf_drop "$CD" \
    --x2_epochs 2 --x2_lr 1e-4 --x2_mult 3.0 --x2_warm 300 \
    --bs 256 --tok 100000 --wd 0.05 --ema 0.999 --eval_every 1500 \
    --data_dev cpu --fp16 1 --seed "$SEED"
}

run_v2 "gemini_v6cf_v2_s214_d1113"      "$F7E_WEIGHTS/gemini_v6cf_priv_s214/pre.pt"      256 0.60 0.35 0.25 501
run_v2 "gemini_v6cf_v2_s213_d320_d1113" "$F7E_WEIGHTS/gemini_v6cf_priv_d320_s213/pre.pt" 320 0.60 0.35 0.25 502
run_v2 "gemini_v6cf_v2_s215_d320_d1113" "$F7E_WEIGHTS/gemini_v6cf_priv_d320_s215/pre.pt" 320 0.65 0.40 0.25 503

echo "All 3 V2 d1113 models trained."
