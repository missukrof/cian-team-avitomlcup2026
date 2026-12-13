#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
B=ln/colab/build; K=$B/f13kit; PY=${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack/avito-ranker/.venv/bin/python
rm -rf "$K"; mkdir -p "$K/ln/tests" "$K/ref/logs"
rsync -a --exclude __pycache__ --exclude .pytest_cache e11x/avito-ranker-v8 e11x/env "$K/"
cp ln/__init__.py ln/data.py ln/x2.py ln/build_hitem.py "$K/ln/"
cp ln/tests/conftest.py ln/tests/test_x2.py "$K/ln/tests/"
cp e11x/train_dom.parquet f13/colab_f13.sh "$K/"
cp e11x/ref/result_e11_s82.json "$K/ref/"; cp e11x/ref/logs/domain_e11.json "$K/ref/logs/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -cf "$B/f13_kit.tar" -C "$B" f13kit
ARMS=${F13_ARMS:-"f13a_s82:82:1:1:f13a f13b_s83:83:1:1:f13b f13c_s84:84:1:1:f13c"}
for spec in $ARMS; do
  IFS=: read -r tag seed x2 cf ch <<< "$spec"
  "$PY" -I f13/make_f13_notebook.py "$B/f13_$tag.ipynb" "$tag:$seed:$x2:$cf" "$ch"
done
echo "kit: $(du -h "$B/f13_kit.tar" | cut -f1), sha256 $(shasum -a 256 "$B/f13_kit.tar" | cut -c1-16)"
