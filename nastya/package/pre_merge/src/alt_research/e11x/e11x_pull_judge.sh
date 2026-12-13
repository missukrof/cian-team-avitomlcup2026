#!/usr/bin/env bash
set -uo pipefail
cd ${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack
SSH=(ssh -o ConnectTimeout=20 -o BatchMode=yes "${JH_HOST:?set JH_HOST}")
A=${WORK_ROOT:-.}/alt_2026-11-27; R=$A/e11x/res
for s in e11c0_s82 e11x_s82 logs; do
  sz=$(tools/rclone size --json "gdrive:avito_s10_v2/slot_e11x_$s.tar" 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('bytes', 0))" 2> /dev/null || echo 0)
  if [ "${sz:-0}" -lt 1000 ]; then echo "$s: slot empty - skipped"; continue; fi
  echo "$s: $((sz / 1048576)) MB -> hub"
  tools/rclone cat "gdrive:avito_s10_v2/slot_e11x_$s.tar" | "${SSH[@]}" "mkdir -p $R && cd $R && tar -xf - --exclude 'e5c_*'" || echo "$s: transfer FAILED"
done
"${SSH[@]}" "df -h hub/ | tail -1; ls $R | wc -l"
"${SSH[@]}" "cd $A/judge && ALT_H=$A/judge/H/ OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6 ${PY_TORCH:-python3} -I re/r71_e11x_judge.py $R 2>&1 | grep -v '^\[ *[0-9]*s\]   [a-z_]*[:@]' | tail -40"
