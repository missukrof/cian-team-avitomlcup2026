#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NASTYA="$(cd "$HERE/.." && pwd)"; REPO="$(cd "$NASTYA/.." && pwd)"
OUT="${1:?usage: run_export_b96.sh <out_dir>}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
PY="${PY:-python3}"
: "${AVITO_RAW:?set AVITO_RAW to the competition data folder}"
AVITO_RAW="$(cd "$AVITO_RAW" && pwd)"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:-$REPO/../../..}"; ARTIFACTS_ROOT="$(cd "$ARTIFACTS_ROOT" && pwd)"
NASTYA_ART="${NASTYA_ART:-$ARTIFACTS_ROOT/nastya/package}"
ART_MB="$NASTYA_ART/pre_merge/main_branch/hack"
MB="$OUT/_main_branch_hack"
rm -rf "$MB"; mkdir -p "$MB/solution" "$MB/files"
for e in "$ART_MB"/*; do n="$(basename "$e")"; case "$n" in solution|avito-ranker|files) ;; *) ln -s "$e" "$MB/$n" ;; esac; done
cp -R "$NASTYA/src/export_b96/probes" "$MB/solution/probes"
cp -R "$NASTYA/src/avito_ranker" "$MB/avito-ranker"
rm -rf "$MB/avito-ranker/artifacts"
ln -s "$ART_MB/avito-ranker/artifacts" "$MB/avito-ranker/artifacts"
ln -s "$AVITO_RAW" "$MB/files/competition"
cd "$MB"
MAIN_BRANCH_ROOT="$MB" ALT_INTERFACE="$NASTYA_ART/pre_merge/main_branch/alt_interface" "$PY" -B -I \
  "$NASTYA/best-solution/training/alt-branch/b96parts/export_b96parts.py" "$OUT" 2>&1 | tee "$OUT/export_b96parts.log"
REF="$NASTYA_ART/pre_merge/best-solution/inputs/scores/b96parts"
for f in b96parts_val b96parts_val_k4 b96parts_val_k7 b96parts_test; do
  "$PY" -B -I - "$OUT/$f.parquet" "$REF/$f.parquet" <<'PYEOF' | tee "$OUT/compare_$f.json"
import hashlib, json, sys
import numpy as np
import polars as pl
a, b = pl.read_parquet(sys.argv[1]), pl.read_parquet(sys.argv[2])
cols = {}
for c in a.columns:
    if c in ("feed_id", "item_id"):
        continue
    x, y = a[c].to_numpy().astype(np.float64), b[c].to_numpy().astype(np.float64)
    cols[c] = {"max_abs_diff": float(np.abs(x - y).max()), "identical_rows": int((x == y).sum())}
print(json.dumps({"file": sys.argv[1].rsplit("/", 1)[-1], "md5_rebuilt": hashlib.md5(open(sys.argv[1], "rb").read()).hexdigest(),
                  "md5_delivered": hashlib.md5(open(sys.argv[2], "rb").read()).hexdigest(), "frame_equal": a.equals(b), "rows": a.height,
                  "keys_equal": a.select("feed_id", "item_id").equals(b.select("feed_id", "item_id")), "columns": cols}))
PYEOF
done
cmp "$OUT/fm_w.json" "$REF/fm_w.json" && echo "fm_w.json identical" | tee -a "$OUT/compare_fm_w.txt"
