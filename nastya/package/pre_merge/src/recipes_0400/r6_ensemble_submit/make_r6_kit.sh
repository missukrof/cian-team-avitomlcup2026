#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
B=$ROOT/recipes_0400/r6_ensemble_submit/build
K=$B/r6_kit
PY=${PY:-/usr/local/bin/python3.10}
rm -rf "$K" && mkdir -p "$K/recipes_0400"
cp "$ROOT/recipes_0400/__init__.py" "$K/recipes_0400/"
rsync -a --exclude __pycache__ --exclude .pytest_cache "$ROOT/recipes_0400/common" "$K/recipes_0400/"
rsync -a --exclude __pycache__ --exclude .pytest_cache --exclude build "$ROOT/recipes_0400/r6_ensemble_submit" "$K/recipes_0400/"
cp "$ROOT/recipes_0400/r6_ensemble_submit/colab_r6.sh" "$K/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -cf "$B/r6_kit.tar" -C "$B" r6_kit
"$PY" -m recipes_0400.r6_ensemble_submit.make_r6_notebook "$B"
echo "Recipe 6 kit ready: $B/r6_kit.tar"
