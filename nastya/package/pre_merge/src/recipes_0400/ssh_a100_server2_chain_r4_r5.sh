#!/usr/bin/env bash
set -euo pipefail

BASE=/ephemeral/avito
PY="$BASE/venv/bin/python"
DATA="$BASE/competition"
STORE="$BASE/store"
LOG="$BASE/server2_chain_r4_r5.log"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }

say "=== AUTO-CHAIN WATCHER STARTED (waiting for train_r2 to finish) ==="
while pgrep -f "recipes_0400\.r2_deep_cf\.train_r2" >/dev/null 2>&1; do
  sleep 60
done
sleep 10
say "r2_cf_full_s82 finished! Starting r1_xdec_s82 -> r4_argus_s42 -> r5_cascade_kd_s82..."

bash "$BASE/ssh_a100_server2_r1_xdec.sh" 2>&1 | tee -a "$LOG"
say "r1_xdec_s82 finished! Starting Recipe 4 (r4_argus_s42)..."

KIT4="$BASE/kits/r4_kit"
RUN4="$BASE/run_r4_argus_s42"
mkdir -p "$RUN4/out" "$RUN4/manifests"
export PYTHONPATH="$KIT4"

say "Auto-discovering Stage-1 outputs in $BASE ..."
"$PY" -m recipes_0400.common.auto_manifest --drive-dir "$BASE" --out-dir "$RUN4/manifests" 2>&1 | tee -a "$LOG"
STAGE1_ARG=()
if [ -s "$RUN4/manifests/stage1_manifest.json" ] && [ "$(cat "$RUN4/manifests/stage1_manifest.json")" != "{}" ]; then
  STAGE1_ARG=(--stage1-json "$RUN4/manifests/stage1_manifest.json")
fi

say "Running r4_argus_s42 (cb=1500, lgb=1500, tabm=4 ep)..."
"$PY" -m recipes_0400.r4_argus_stack.train_r4 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT4/train_dom.parquet" \
  --out-dir "$RUN4/out" --tag r4_argus_s42 "${STAGE1_ARG[@]}" \
  --cb-iters 1500 --lgb-iters 1500 --tabm-epochs 4 --device cuda 2>&1 | tee -a "$LOG"

say "Uploading r4_argus_s42/out to gdrive:avito_s10_v2/run_r4_argus_s42/out ..."
rclone copy "$RUN4/out" "gdrive:avito_s10_v2/run_r4_argus_s42/out" --exclude "*.pt" 2>&1 | tee -a "$LOG"
say "=== r4_argus_s42 COMPLETE AND UPLOADED ==="

KIT5="$BASE/kits/r5_kit"
RUN5="$BASE/run_r5_cascade_kd_s82"
mkdir -p "$RUN5/out" "$RUN5/manifests"
export PYTHONPATH="$KIT5"

say "Auto-discovering Stage-1+R4 outputs for Recipe 5..."
"$PY" -m recipes_0400.common.auto_manifest --drive-dir "$BASE" --out-dir "$RUN5/manifests" 2>&1 | tee -a "$LOG"
S1_ARG5=()
if [ -s "$RUN5/manifests/stage1_manifest.json" ] && [ "$(cat "$RUN5/manifests/stage1_manifest.json")" != "{}" ]; then
  S1_ARG5=(--stage1-json "$RUN5/manifests/stage1_manifest.json")
fi

say "Running r5_cascade_kd_s82 (mode=both, d_top40=384, d_kd=320, kd_arch=xdec, epochs=2)..."
"$PY" -m recipes_0400.r5_cascade_kd.train_r5 \
  --data "$DATA" --store "$STORE" --dom-table "$KIT5/train_dom.parquet" \
  --out-dir "$RUN5/out" --tag r5_cascade_kd_s82 --mode both "${S1_ARG5[@]}" \
  --d-top40 384 --d-kd 320 --kd-arch xdec --epochs 2 --device cuda 2>&1 | tee -a "$LOG"

say "Uploading r5_cascade_kd_s82/out to gdrive:avito_s10_v2/run_r5_cascade_kd_s82/out ..."
rclone copy "$RUN5/out" "gdrive:avito_s10_v2/run_r5_cascade_kd_s82/out" --exclude "*.pt" 2>&1 | tee -a "$LOG"
say "=== ALL SERVER #2 CHAIN JOBS (R4 + R5) COMPLETE AND UPLOADED ==="
