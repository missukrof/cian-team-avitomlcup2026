#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT"

chmod +x recipes_0400/r*/colab_r*.sh recipes_0400/r*/make_r*_kit.sh

for script in \
  recipes_0400/r1_unified_fusion/make_r1_kit.sh \
  recipes_0400/r2_deep_cf/make_r2_kit.sh \
  recipes_0400/r3_debiased_top3/make_r3_kit.sh \
  recipes_0400/r4_argus_stack/make_r4_kit.sh \
  recipes_0400/r5_cascade_kd/make_r5_kit.sh \
  recipes_0400/r6_ensemble_submit/make_r6_kit.sh; do
  echo "=== Building $script ==="
  bash "$script"
done
echo "=== ALL 6 COLAB KITS AND NOTEBOOKS BUILT SUCCESSFULLY ==="
