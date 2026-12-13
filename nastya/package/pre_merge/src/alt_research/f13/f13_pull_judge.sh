#!/usr/bin/env bash
set -uo pipefail
R=${WORK_ROOT:-.}/f13/res; mkdir -p "$R"
cd ${MAIN_DATA_ROOT:-.}
rc() { perl -e 'alarm 900; exec @ARGV' tools/rclone "$@"; }
[ -e "$R/e5_e11_s82_hold.parquet" ] || ln -s ${MAIN_DATA_ROOT:-.}/e11_results/x/e5_e11_s82_hold.parquet "$R/"
if [ ! -s "$R/e5_e11xs_s82_hold.parquet" ]; then
  sz=$(rc size --json gdrive:avito_s10_v2/slot_e11xs_e11xs_s82.tar 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('bytes', 0))" 2> /dev/null || echo 0)
  [ "${sz:-0}" -gt 1000 ] && rc cat gdrive:avito_s10_v2/slot_e11xs_e11xs_s82.tar | tar -xf - -C "$R" e5_e11xs_s82_hold.parquet 2> /dev/null
fi
done_tags=()
for t in "$@"; do
  sz=$(rc size --json "gdrive:avito_s10_v2/slot_f13_$t.tar" 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('bytes', 0))" 2> /dev/null || echo 0)
  if [ "${sz:-0}" -lt 1000 ]; then echo "$t: slot empty - not finished"; continue; fi
  rc cat "gdrive:avito_s10_v2/slot_f13_$t.tar" | tar -xf - -C "$R" --include "e5_${t}_val*.parquet" --include "e5_${t}_test.parquet" \
    --include "e5_${t}_hold.parquet" --include "result_${t}.json" --include "x2cand_x2f_hold.parquet" --include "cfcand_cf1.json" \
    && done_tags+=("$t") || echo "$t: transfer FAILED"
done
[ ${#done_tags[@]} -gt 0 ] || { echo "nothing finished yet"; exit 1; }
[ -s "$R/x2cand_x2f_hold.parquet" ] && cp "$R/x2cand_x2f_hold.parquet" "$R/x2cand_x2_hold.parquet"
cd ${WORK_ROOT:-.} && OMP_NUM_THREADS=4 ${MAIN_DATA_ROOT:-.}/avito-ranker/.venv/bin/python -I re/r83_pool.py "$R" "${done_tags[@]}" 2>&1 \
  | grep -E "single|pool of|HONEST|RULE|fixed form|verdict" | cut -c12-
echo "file: python -I re/r83_sub.py ${MAIN_DATA_ROOT:-.}/ 0.2 submissions/<name>.parquet $(printf "$R/e5_%s_test.parquet " "${done_tags[@]}")"
