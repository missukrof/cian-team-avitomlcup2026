#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=$ROOT/ln/colab/build
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
K=$stage/top3kit
mkdir -p "$K/ln/tests" "$K/ref/logs"
rsync -a --exclude __pycache__ --exclude .pytest_cache "$ROOT/top3/avito-ranker-v8" "$ROOT/top3/env" "$K/"
cp "$ROOT/top3/ln/__init__.py" "$ROOT/top3/ln/data.py" "$ROOT/top3/ln/x2.py" "$K/ln/"
cp "$ROOT/top3/ln/tests/conftest.py" "$ROOT/top3/ln/tests/test_x2.py" "$K/ln/tests/"
cp "$ROOT/top3/train_dom.parquet" "$ROOT/top3/colab_top3.sh" "$K/"
cp "$ROOT/top3/fingerprint.py" "$ROOT/top3/store_fingerprint.json" "$K/"
cp "$ROOT/recipes_0400/common/submit_scores.py" "$ROOT/recipes_0400/common/metrics.py" "$ROOT/data/sample_submission.parquet" "$K/"
cp "$ROOT/top3/ref/hold_ids.parquet" "$ROOT/top3/ref/result_e11_s82.json" "$K/ref/"
cp "$ROOT/top3/ref/logs/domain_e11.json" "$K/ref/logs/"
( cd "$K" && find . -type f ! -name SHA256SUMS_kit | sort | xargs shasum -a 256 > SHA256SUMS_kit )
COPYFILE_DISABLE=1 tar -cf "$stage/top3_kit.tar" -C "$stage" top3kit
mv "$stage/top3_kit.tar" "$B/top3_kit.tar"
echo "kit: $(du -h "$B/top3_kit.tar" | cut -f1), sha256 $(shasum -a 256 "$B/top3_kit.tar" | cut -c1-16)"

