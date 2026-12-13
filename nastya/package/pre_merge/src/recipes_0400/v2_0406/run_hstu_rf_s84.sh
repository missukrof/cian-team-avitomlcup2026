#!/bin/bash
set -euo pipefail
STORE=${TMP_ROOT:-tmp}/avito_v2/store
WORK=${WORK_ROOT:-.}/v2_work
MANIFEST=$WORK/e1_manifest.txt
LOG=$WORK/logs/hstu_rf_s84.log
mkdir -p "$WORK/logs" "$WORK/out/run_hstu_rf_s84/out"
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
ready() {
  local sz rel f got
  while read -r sz rel; do
    [ -n "$sz" ] || continue
    f="$STORE/$rel"
    [ -f "$f" ] || return 1
    got=$(stat -c %s "$f")
    [ "$got" = "$sz" ] || return 1
  done < "$MANIFEST"
}
say "waiting for draw e1 (32 files) before hstu_rf_s84"
until ready; do
  n=$(find "$STORE" -name '*_e1.npy' | wc -l)
  say "e1 files present: $n/32"
  sleep 60
done
while pgrep -f 'tar xf -' >/dev/null; do
  say "sizes match, waiting for tar to exit"
  sleep 5
done
say "e1 complete; starting hstu_rf_s84 arch=hstu_rf d=384 seed=84 epochs=4 lr=4.0e-4 draws=2 berkson=0.40/24 future_x2=0.30"
export PYTHONPATH=$WORK/kits/v2_kit
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RCLONE_CONFIG=$WORK/rclone.conf
export PATH=$WORK/bin:$PATH
exec "$WORK/venv/bin/python" -m recipes_0400.v2_0406.train_v2 \
  --data ${AVITO_RAW:-data/competition} \
  --store "$STORE" \
  --dom-table "$WORK/kits/v2_kit/train_dom.parquet" \
  --out-dir "$WORK/out/run_hstu_rf_s84/out" \
  --tag hstu_rf_s84 --arch hstu_rf --d 384 --seed 84 \
  --epochs 4 --batch-feeds 64 --lr 4.0e-4 --draws 2 --val-every 10000 \
  --gdrive-dir gdrive:avito_s10_v2/run_hstu_rf_s84/out --device cuda \
  --berkson-inj-prob 0.40 --berkson-inj-k 24 --future-x2-vt-w 0.30
