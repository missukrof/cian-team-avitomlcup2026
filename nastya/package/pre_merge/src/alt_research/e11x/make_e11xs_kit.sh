#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
B=ln/colab/build; K=$B/e11xskit
rm -rf "$K"; mkdir -p "$K/ln/tests" "$K/ref/logs"
rsync -a --exclude __pycache__ --exclude .pytest_cache e11x/avito-ranker-v8 e11x/env "$K/"
cp ln/__init__.py ln/data.py ln/x2.py "$K/ln/"
cp ln/tests/conftest.py ln/tests/test_x2.py "$K/ln/tests/"
cp e11x/train_dom.parquet e11x/colab_e11xs.sh "$K/"
cp e11x/ref/result_e11_s82.json "$K/ref/"; cp e11x/ref/logs/domain_e11.json "$K/ref/logs/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -cf "$B/e11xs_kit.tar" -C "$B" e11xskit
${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack/avito-ranker/.venv/bin/python -I e11x/make_e11xs_notebook.py "$B/e11xs.ipynb"
echo "kit: $(du -h "$B/e11xs_kit.tar" | cut -f1), sha256 $(shasum -a 256 "$B/e11xs_kit.tar" | cut -c1-16)"
