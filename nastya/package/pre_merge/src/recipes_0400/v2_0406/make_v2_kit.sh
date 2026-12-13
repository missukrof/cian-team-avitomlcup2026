#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT_DIR="$ROOT/recipes_0400/v2_0406/dist"
STAGE="$OUT_DIR/v2_kit"
rm -rf "$STAGE"
mkdir -p "$STAGE/ln" "$STAGE/recipes_0400"

cp "$ROOT"/ln/*.py "$STAGE/ln/"
for sub in common r1_unified_fusion r2_deep_cf r3_debiased_top3 r4_argus_stack r5_cascade_kd r6_ensemble_submit v2_0406 v3_0410 v4_0410; do
  cp -R "$ROOT/recipes_0400/$sub" "$STAGE/recipes_0400/"
  rm -rf "$STAGE/recipes_0400/$sub/dist" "$STAGE/recipes_0400/$sub/kit"
done
cp "$ROOT/recipes_0400/__init__.py" "$STAGE/recipes_0400/" 2>/dev/null || touch "$STAGE/recipes_0400/__init__.py"
if [ -f "$ROOT/analysis/cache/train_dom.parquet" ]; then
  cp "$ROOT/analysis/cache/train_dom.parquet" "$STAGE/train_dom.parquet"
fi

find "$STAGE" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" \( -name "*.tar" -o -name "*.tar.gz" -o -name "*.pt" -o -name "*.pyc" -o -name "*.parquet" -o -name "*.npy" -o -name "*.npz" \) -delete 2>/dev/null || true

tar -czf "$OUT_DIR/v2_kit_code.tar.gz" -C "$OUT_DIR" v2_kit
rm -f "$OUT_DIR/v2_kit.tar" "$OUT_DIR/v2_kit.tar.gz"
shasum -a 256 "$OUT_DIR/v2_kit_code.tar.gz" > "$OUT_DIR/SHA256SUMS_v2_kit"
echo "BUILT: $OUT_DIR/v2_kit_code.tar.gz ($(du -h "$OUT_DIR/v2_kit_code.tar.gz" | awk '{print $1}'))"
cat "$OUT_DIR/SHA256SUMS_v2_kit"
