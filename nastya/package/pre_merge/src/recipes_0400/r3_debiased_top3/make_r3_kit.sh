#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
B=$ROOT/recipes_0400/r3_debiased_top3/build
K=$B/r3_kit
PY=${PY:-/usr/local/bin/python3.10}
rm -rf "$K" && mkdir -p "$K/recipes_0400" "$K/ln"
cp "$ROOT/recipes_0400/__init__.py" "$K/recipes_0400/"
rsync -a --exclude __pycache__ --exclude .pytest_cache "$ROOT/recipes_0400/common" "$K/recipes_0400/"
rsync -a --exclude __pycache__ --exclude .pytest_cache --exclude build "$ROOT/recipes_0400/r1_unified_fusion" "$K/recipes_0400/"
rsync -a --exclude __pycache__ --exclude .pytest_cache --exclude build "$ROOT/recipes_0400/r3_debiased_top3" "$K/recipes_0400/"
cp "$ROOT/ln/__init__.py" "$ROOT/ln/data.py" "$ROOT/ln/x2.py" "$ROOT/ln/build_hitem.py" "$K/ln/"
cp "$ROOT/e11x/train_dom.parquet" "$K/"
cp "$ROOT/recipes_0400/r3_debiased_top3/colab_r3.sh" "$K/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -cf "$B/r3_kit.tar" -C "$B" r3_kit
"$PY" -m recipes_0400.r3_debiased_top3.make_r3_notebook "$B"
echo "Recipe 3 kit ready: $B/r3_kit.tar"
