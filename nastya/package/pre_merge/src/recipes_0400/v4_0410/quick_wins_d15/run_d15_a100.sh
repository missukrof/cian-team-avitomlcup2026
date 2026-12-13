#!/usr/bin/env bash
set -euo pipefail

WORK=runs/avito
DATA="$WORK/competition"
STORE="$WORK/store"
PY="$WORK/venv/bin/python"
D15_DIR="$WORK/run_d15_quick_wins"
LOG="$D15_DIR/d15_pipeline.log"
GDRIVE="gdrive:avito_s10_v2/run_d15_quick_wins"

mkdir -p "$D15_DIR/orth" "$D15_DIR/eval"
export PYTHONPATH="$WORK/kits/v2_kit"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export POLARS_MAX_THREADS=4

say() { printf "[%s] %s\n" "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

say "=== [D15] START: D5 (Shuffle Detector) -> D2+D3 (Orthogonal + EASE^R) -> D1+D2+D4 Audit ==="

if [ ! -s "$STORE/rand_feeds_pub.parquet" ]; then
  say ">>> Step 1/3: D5 Randomized-Feed Detector"
  nice -n 19 ionice -c3 "$PY" -m recipes_0400.v4_0410.quick_wins_d15.detect_rand_feeds_d5 \
    --data "$DATA" --out "$STORE/rand_feeds_pub.parquet" 2>&1 | tee -a "$LOG"
  say "<<< DONE D5"
fi

if [ ! -s "$D15_DIR/orth/d15_orth_test.parquet" ]; then
  say ">>> Step 2/3: D2+D3 Build Orthogonal Features (A-F) + Closed-Form EASE^R"
  nice -n 19 ionice -c3 "$PY" -m recipes_0400.v4_0410.quick_wins_d15.build_orthogonal_features_d23 \
    --data "$DATA" --out-dir "$D15_DIR/orth" --ease-k 3500 --ease-reg 500.0 2>&1 | tee -a "$LOG"
  say "<<< DONE D2+D3 Features"
fi

say ">>> Step 3/3: D1 + D2 + D3 + D4 Strict 4-Regime Audit vs REAL final6 (0.39924 LB)"
nice -n 19 ionice -c3 "$PY" -m recipes_0400.v4_0410.quick_wins_d15.eval_d1_d2_d4_over_final6 \
  --bundle "$D15_DIR/d15_final6_bundle.npz" \
  --orth-dir "$D15_DIR/orth" \
  --out-dir "$D15_DIR/eval" \
  --tdft-joint "$WORK/run_tdft_joint_v2_s84/out" 2>&1 | tee -a "$LOG"

if command -v rclone >/dev/null 2>&1; then
  rclone copy "$D15_DIR/eval" "$GDRIVE/eval" --transfers 2 2>&1 | tee -a "$LOG" || true
  rclone copy "$D15_DIR/orth/d15_orth_meta.json" "$GDRIVE/orth" 2>&1 | tee -a "$LOG" || true
  rclone copy "$STORE/rand_feeds_pub.json" "$GDRIVE" 2>&1 | tee -a "$LOG" || true
fi

say "=== [D15] ALL DONE! ==="
