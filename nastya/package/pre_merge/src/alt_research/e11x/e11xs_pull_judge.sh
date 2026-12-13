#!/usr/bin/env bash
set -uo pipefail
cd ${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack
SSH=(ssh -o ConnectTimeout=20 -o BatchMode=yes "${JH_HOST:?set JH_HOST}")
A=${WORK_ROOT:-.}/alt_2026-11-27; R=$A/e11x/res_full
sz=$(tools/rclone size --json "gdrive:avito_s10_v2/slot_e11xs_e11xs_s82.tar" 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('bytes', 0))" 2> /dev/null || echo 0)
[ "${sz:-0}" -ge 1000 ] || { echo "slot_e11xs_e11xs_s82.tar is empty - the run has not finished"; exit 1; }
tools/rclone cat "gdrive:avito_s10_v2/slot_e11xs_e11xs_s82.tar" | "${SSH[@]}" "mkdir -p $R && cd $R && tar -xf - --exclude 'e5c_*'" || { echo "transfer FAILED"; exit 1; }
tools/rclone cat "gdrive:avito_s10_v2/slot_e11s82_results.tar" | "${SSH[@]}" "cd $R && tar -xf - --wildcards 'e5_e11_s82_*' 'e5j_e11_s82_*'" || { echo "twin transfer FAILED"; exit 1; }
tools/rclone cat "gdrive:avito_s10_v2/slot_e11xs_logs.tar" 2> /dev/null | "${SSH[@]}" "mkdir -p $R/logs && cd $R/logs && tar -xf - 2> /dev/null" || true
"${SSH[@]}" "df -h hub/ | tail -1; ls $R | wc -l"
"${SSH[@]}" "cd $A/judge && ALT_H=$A/judge/H/ OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6 ${PY_TORCH:-python3} -I re/r71_e11x_judge.py $R e11xs_s82 e11_s82 x2cand_x2f_hold.parquet 2>&1 | grep -v '^\[ *[0-9]*s\]   [a-z_]*[:@]' | tail -40"
"${SSH[@]}" "cd $A/judge && ALT_H=$A/judge/H/ OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6 ${PY_TORCH:-python3} -I re/r72_swap.py $R e11xs_s82 e11_s82 2>&1 | grep -v '^\[ *[0-9]*s\]   [a-z_]*:long' | tail -25"
