#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
B=ln/colab/build; K=$B/e12kit; PY=${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack/avito-ranker/.venv/bin/python
rm -rf "$K"; mkdir -p "$K/ln/tests" "$K/ref/logs"
rsync -a --exclude __pycache__ --exclude .pytest_cache e11x/avito-ranker-v8 e11x/env "$K/"
cp ln/__init__.py ln/data.py ln/x2.py "$K/ln/"
cp ln/tests/conftest.py ln/tests/test_x2.py "$K/ln/tests/"
cp e11x/train_dom.parquet e12/colab_e12.sh "$K/"
cp e8kd_colab/fingerprint.py e8kd_colab/store_fingerprint.json "$K/"
cp e11x/ref/result_e11_s82.json "$K/ref/"; cp e11x/ref/logs/domain_e11.json "$K/ref/logs/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -cf "$B/e12_kit.tar" -C "$B" e12kit
ARMS=${E12_ARMS:-"e12a_s82:82:1:e12a e12b_s83:83:1:e12b e12k_s84:84:0:e12k"}
for spec in $ARMS; do
  IFS=: read -r tag seed x2 ch <<< "$spec"
  "$PY" -I e12/make_e12_notebook.py "$B/e12_$tag.ipynb" "$tag:$seed:$x2" "$ch"
done
echo "kit: $(du -h "$B/e12_kit.tar" | cut -f1), sha256 $(shasum -a 256 "$B/e12_kit.tar" | cut -c1-16)"
