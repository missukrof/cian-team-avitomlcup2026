#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
H=$PWD
OUT=$H/v8-sfr-bundle.zip
TMP=$(mktemp -d)
mkdir -p "$TMP/avito-ranker-v2/scripts" "$TMP/avito-ranker-v7" "$TMP/avito-ranker-v8"
cp -R avito-ranker-v2/avito_ranker_v2 avito-ranker-v2/tests avito-ranker-v2/pyproject.toml avito-ranker-v2/README.md "$TMP/avito-ranker-v2/"
cp avito-ranker-v2/scripts/setup_env.sh "$TMP/avito-ranker-v2/scripts/"
cp -R avito-ranker-v7/avito_ranker_v7 avito-ranker-v7/pyproject.toml "$TMP/avito-ranker-v7/"
cp -R avito-ranker-v8/avito_ranker_v8 avito-ranker-v8/tests avito-ranker-v8/scripts avito-ranker-v8/README.md "$TMP/avito-ranker-v8/"
cp files/files_manifest.sha256 "$TMP/avito-ranker-v8/files_manifest.sha256"
find "$TMP" -name "__pycache__" -type d -prune -exec rm -rf {} +
find "$TMP" -name ".DS_Store" -delete
rm -f "$OUT"
( cd "$TMP" && zip -q -r - . ) > "$OUT"
rm -rf "$TMP"
ls -la "$OUT"; shasum -a 256 "$OUT"
