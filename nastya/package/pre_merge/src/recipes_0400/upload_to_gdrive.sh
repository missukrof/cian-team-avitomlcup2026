#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RCLONE=${RCLONE:-${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack/tools/rclone}
REMOTE=${REMOTE:-gdrive:avito_s10_v2/recipes_0400}

echo "=== Checking Google Drive connection ==="
"$RCLONE" lsf gdrive:avito_s10_v2/ >/dev/null || {
  echo "ERROR: rclone token expired. Run: $RCLONE config reconnect gdrive:"
  exit 1
}

echo "=== Uploading 6 SHA256-verified Colab kits -> $REMOTE/kits/ ==="
"$RCLONE" mkdir "$REMOTE/kits" "$REMOTE/notebooks" "$REMOTE/anchor_base96"
for f in "$ROOT"/recipes_0400/r*/build/r*_kit.tar; do
  echo "  -> $(basename "$f") ($(du -h "$f" | cut -f1))"
  "$RCLONE" copyto "$f" "$REMOTE/kits/$(basename "$f")" --progress
done

echo "=== Uploading 16 recipe notebooks + 00_START_HERE_COLAB.ipynb -> $REMOTE/notebooks/ ==="
"$RCLONE" copyto "$ROOT/recipes_0400/00_START_HERE_COLAB.ipynb" "$REMOTE/00_START_HERE_COLAB.ipynb"
for f in "$ROOT"/recipes_0400/r*/build/*.ipynb; do
  "$RCLONE" copyto "$f" "$REMOTE/notebooks/$(basename "$f")"
done

echo "=== Uploading base96 anchor scores -> $REMOTE/anchor_base96/ ==="
for f in base96_val.parquet base96_val_k4.parquet base96_val_k7.parquet base96_test.parquet; do
  [ -f "$ROOT/interface/$f" ] && "$RCLONE" copyto "$ROOT/interface/$f" "$REMOTE/anchor_base96/$f"
done

echo "=== Verifying uploaded files on Google Drive ==="
"$RCLONE" ls "$REMOTE"
echo "=== GOOGLE DRIVE READY: open $REMOTE/00_START_HERE_COLAB.ipynb in Colab and click Run All! ==="
