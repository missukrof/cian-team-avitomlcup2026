#!/usr/bin/env bash
set -euo pipefail
ZIP=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")/.."
mkdir -p artifacts logs
unzip -o -q "$ZIP"
shasum -a 256 -c --quiet logs/results_sfr.sha256 && echo "sha256 OK"
for v in artifacts/v8_s[0-9]_c[23]_val.parquet; do
  [ -f "$v" ] || continue
  for k in 2 5; do cp "$v" "${v%_val.parquet}_val_s$k.parquet"; done
done
cat logs/sfr_decisions.txt
CH=$(cat logs/sfr_choice.txt 2>/dev/null || echo s0)
echo
echo "in-key judge (from the avito-ranker root; ~40 min):"
echo "  V7_GROUPS=\"SFR=../avito-ranker-v8/artifacts/v8_${CH}_c3;SFR2=../avito-ranker-v8/artifacts/v8_${CH}_c3,../avito-ranker-v8/artifacts/v8_s3_c3\" \\"
echo "    .venv/bin/python -I -u ../solution/probes/final_variants_probe.py > artifacts/final_variants_sfr_\$(date +%F).log 2>&1"
