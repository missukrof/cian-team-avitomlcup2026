#!/usr/bin/env bash
# Rebuild sasha_FULL_ALL11_w490_PRELEAK_test.parquet (42 % of m1a, 36.7 % of LogProbMix) and its leak-ruled twin sasha_FULL_ALL11_w490_FINAL_test.parquet.
#   AVITO_RAW=<competition data> PY=<python with numpy, polars 1.14, click> bash rebuild_preleak.sh <out_dir>
# Code: package/pre_merge/src/stack/build_x2_file_ext.py, leak_sub.py, leak_link_sub.py. They read $HOME/avito_cup/... and
# $AVITO_RAW (or $HOME/shared/sasha/avito_cup/data/competition), so this script builds that tree out of links to ARTIFACTS_ROOT
# (same approach as freeze_1112/repro_b5.sh) and runs the STEP 2 command of package/pre_merge/scripts/build_all11_pe6_w490_sub.sh
# with the December blocks in their original float64 files (december_stack_float64/).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$HERE/../package"; PKG="$(cd "$PKG" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
ART="${ARTIFACTS_ROOT:-$REPO/..}"; ART="$(cd "$ART" && pwd)"
ART_S="$ART/sasha"
if [[ ! -d "$ART_S/package/model_submissions" && -d "$PKG/model_submissions" ]]; then
  ART_S="$(cd "$HERE/.." && pwd)"
fi
OUT="${1:?usage: rebuild_preleak.sh <out_dir>}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
PY="${PY:-python3}"; PY="$(command -v "$PY")"
: "${AVITO_RAW:?set AVITO_RAW to the competition data folder}"
L="$ART_S/package/model_submissions/pre_merge/legacy_foundation_blocks"; XB="$L/x2_base_and_rules"; D="${DEC_DIR:-$ART_S/november_foundation/december_stack_float64}"   # DEC_DIR: other December blocks (e.g. rebuilt by check_december_blocks.py)
T="$OUT/_home"; rm -rf "$T"; mkdir -p "$T/avito_cup/out/valfinal" "$T/avito_cup/out/f5fut" "$T/avito_cup/out/m1" "$T/avito_cup/submissions" \
  "$T/avito_cup/cup" "$T/avito_cup/data" "$T/shared/sasha/avito_cup/data"
ln -s "$XB/test_lgb_big_bi__rf0.7_lr0.02_l31_K25.parquet" "$T/avito_cup/out/valfinal/test_lgb_big_bi__rf0.7_lr0.02_l31_K25.parquet"
ln -s "$XB/f5fut_test_term.parquet" "$T/avito_cup/out/f5fut/test_term.parquet"
ln -s "$XB/m1_corr_test.parquet" "$T/avito_cup/out/m1/corr_test.parquet"
ln -s "$XB/train_items.parquet" "$T/avito_cup/out/train_items.parquet"
ln -s "$ART_S/november_foundation/runs" "$T/avito_cup/runs"
ln -s "$AVITO_RAW" "$T/avito_cup/data/competition"
ln -s "$AVITO_RAW" "$T/shared/sasha/avito_cup/data/competition"
ln -s "$ART_S/november_foundation/freeze_1112/final_dC_wide_x2m3_f5_m1k01_leak_link20.parquet" "$T/avito_cup/submissions/final_dC_wide_x2m3_f5_m1k01_leak_link20.parquet"
ln -s "$PKG/pre_merge/src/stack/leak_sub.py" "$T/avito_cup/cup/leak_sub.py"
ln -s "$PKG/pre_merge/src/stack/leak_link_sub.py" "$T/avito_cup/cup/leak_link_sub.py"
mkdir -p "$T/venv114/bin" && ln -sf "$PY" "$T/venv114/bin/python"   # leak_*.py call $HOME/venv114/bin/python

COV="$XB/covis_test_w10_h256.parquet"
OLD="--g 0.56:sF@x2trt2 --g 0.20:B_U1__x2trt2n0+U1_e6s0__x2trt2n0 --m1k 0.67 --f5-k 0 --cold-hist 1.005 --covis-lift 1.675 --covis-test $COV --ext-add 0.30:$L/v2_08_groups.parquet --ext-add 0.80:$L/y_V6U10ZS_test.parquet --ext-add 0.25:$L/y_V6G6ZS_test.parquet --ext-add 1.75:$L/y_V6K16ZS_test.parquet --ext-add 0.50:$L/y_V6RS2ZS_test.parquet --ext-add 0.30:$L/y_V6CB1ZS_test.parquet"
TAG=GEMINI_CB1_V7N3x20_F7V2V3top3x4_140_F7L1x3_w025_ALL11_3FAM_w490
cd "$T/avito_cup"
HOME="$T" "$PY" "$PKG/pre_merge/src/stack/build_x2_file_ext.py" --name $TAG $OLD \
    --ext-add 2.00:$D/y_GEMINI_V7N3_test.parquet \
    --ext-add 14.00:$D/y_GEMINI_F7V2V3top3x4_test.parquet \
    --ext-add 0.25:$D/y_GEMINI_F7L1x3_test.parquet \
    --ext-add 4.90:$D/y_GEMINI_ALL11_3FAM_test.parquet 2>&1 | tee "$OUT/build_x2_file_ext.log"
cp -f "$T/avito_cup/submissions/${TAG}_f5.parquet" "$OUT/sasha_FULL_ALL11_w490_PRELEAK_test.parquet"
cp -f "$T/avito_cup/submissions/final_${TAG}_f5_leak_link20.parquet" "$OUT/sasha_FULL_ALL11_w490_FINAL_test.parquet"
md5sum "$OUT"/sasha_FULL_ALL11_w490_*_test.parquet "$ART_S"/package/model_submissions/pre_merge/full_solo_submissions/sasha_FULL_ALL11_w490_*_test.parquet | tee "$OUT/md5.txt"
