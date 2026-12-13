#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
B=ln/colab/build; K=$B/divkit
rm -rf "$K"; mkdir -p "$K/ln/tests" "$K/ln/assets"
cp ln/__init__.py ln/data.py ln/cluster.py ln/feats.py ln/fullstats.py ln/model.py ln/optim.py ln/train.py ln/mkweights.py ln/dump_feats.py "$K/ln/"
cp ln/tests/conftest.py ln/tests/test_ln.py ln/tests/golden_default.json "$K/ln/tests/"
cp ln/assets/rand_p.npz "$K/ln/assets/"
cp ln/colab/colab_div.sh ln/colab/store_fp.py "$K/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -cf "$B/ln_div_kit.tar" -C "$B" divkit
${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack/avito-ranker/.venv/bin/python -I ln/colab/make_div_notebook.py "$B/ln_div.ipynb"
echo "kit: $(du -h "$B/ln_div_kit.tar" | cut -f1), sha256 $(shasum -a 256 "$B/ln_div_kit.tar" | cut -c1-16)"
