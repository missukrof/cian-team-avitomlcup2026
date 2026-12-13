#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
B=cf/colab/build; K=$B/cfkit
rm -rf "$K"; mkdir -p "$K/ln/tests" "$K/ln/assets" "$K/cf/tests"
cp ln/*.py "$K/ln/"
cp ln/tests/conftest.py ln/tests/test_ln.py ln/tests/golden_default.json "$K/ln/tests/"
cp ln/assets/rand_p.npz "$K/ln/assets/"
cp cf/__init__.py cf/corpus.py cf/tables.py cf/embed.py cf/feats.py cf/covis.py cf/twins.py cf/audience.py cf/judge_pair.py "$K/cf/"
cp cf/tests/*.py "$K/cf/tests/"
cp cf/colab/colab_cf.sh "$K/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar --no-xattrs -cf "$B/cf_colab_kit.tar" -C "$B" cfkit
${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack/avito-ranker/.venv/bin/python -I cf/colab/make_notebook.py "$B/cf_colab.ipynb"
echo "kit: $(du -h "$B/cf_colab_kit.tar" | cut -f1), sha256 $(shasum -a 256 "$B/cf_colab_kit.tar" | cut -c1-16)"
