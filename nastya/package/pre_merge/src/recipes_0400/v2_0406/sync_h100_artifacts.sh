#!/bin/bash
set -euo pipefail
RC=${WORK_ROOT:-.}/v2_work/bin/rclone
CFG=${WORK_ROOT:-.}/v2_work/rclone.conf
LOG=${WORK_ROOT:-.}/v2_work/logs/drive_sync_h100.log
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
{
  say "start hstu_rf_s82"
  "$RC" --config "$CFG" copy ${WORK_ROOT:-.}/v2_work/out/run_hstu_rf_s82/out gdrive:avito_s10_v2/run_hstu_rf_s82/out --transfers 4 -v
  say "start xdec_v2_s83"
  "$RC" --config "$CFG" copy ${WORK_ROOT:-.}/v2_work/out/run_xdec_v2_s83/out gdrive:avito_s10_v2/run_xdec_v2_s83/out --transfers 4 -v
  say "start joint80k"
  "$RC" --config "$CFG" copy ${WORK_ROOT:-.}/v2_work/out/run_joint_v2_s82_best80k gdrive:avito_s10_v2/run_joint_v2_s82_best80k --transfers 2 -v
  say "H100_SYNC_DONE"
} >> "$LOG" 2>&1
