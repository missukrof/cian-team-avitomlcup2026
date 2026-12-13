#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
B=ln/colab/build; K=$B/x2bkit
rm -rf "$K"; mkdir -p "$K/ln/tests" "$K/ln/assets"
cp ln/__init__.py ln/data.py ln/cluster.py ln/feats.py ln/fullstats.py ln/model.py ln/optim.py ln/train.py ln/mkweights.py ln/dump_feats.py \
   ln/x2.py ln/x2_check.py ln/x2_deliver.py ln/x2_judge.py ln/x2_layer.py ln/X2_DESIGN.md ln/hist_restore.py ln/arm_judge.py "$K/ln/"
cp ln/tests/conftest.py ln/tests/test_ln.py ln/tests/test_x2.py ln/tests/golden_default.json "$K/ln/tests/"
cp ln/assets/rand_p.npz "$K/ln/assets/"
cp ln/colab/colab_x2b.sh ln/colab/store_fp.py "$K/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -cf "$B/ln_x2b_kit.tar" -C "$B" x2bkit
${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack/avito-ranker/.venv/bin/python -I ln/colab/make_x2b_notebook.py "$B/ln_x2b.ipynb"
echo "kit: $(du -h "$B/ln_x2b_kit.tar" | cut -f1), sha256 $(shasum -a 256 "$B/ln_x2b_kit.tar" | cut -c1-16)"
