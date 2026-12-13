#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
B=ln/colab/build; K=$B/lnkit
mkdir -p "$K/ln/tests" "$K/ln/assets"
cp ln/__init__.py ln/data.py ln/cluster.py ln/feats.py ln/model.py ln/optim.py ln/train.py ln/x2.py "$K/ln/"
cp ln/tests/conftest.py ln/tests/test_ln.py "$K/ln/tests/"
cp ln/assets/rand_p.npz "$K/ln/assets/"
cp ln/colab/colab_ln.sh "$K/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar -cf "$B/ln_colab_kit.tar" -C "$B" lnkit
${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack/avito-ranker/.venv/bin/python -I ln/colab/make_notebook.py "$B/ln_colab.ipynb"
echo "kit: $(du -h "$B/ln_colab_kit.tar" | cut -f1), md5 $(md5 -q "$B/ln_colab_kit.tar"), sha256 $(shasum -a 256 "$B/ln_colab_kit.tar" | cut -c1-16)"
