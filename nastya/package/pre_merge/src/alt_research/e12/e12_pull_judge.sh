#!/usr/bin/env bash
set -uo pipefail
cd ${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack
SSH=(ssh -o ConnectTimeout=20 -o BatchMode=yes "${JH_HOST:?set JH_HOST}")
A=${WORK_ROOT:-.}/alt_2026-11-27; R=$A/e12/res; PY=${PY_TORCH:-python3}
"${SSH[@]}" "mkdir -p $R"
[ -n "$("${SSH[@]}" "ls $R/e5_e11_s82_hold.parquet 2> /dev/null")" ] || tools/rclone cat gdrive:avito_s10_v2/slot_e11s82_results.tar | "${SSH[@]}" "cd $R && tar -xf - e5_e11_s82_hold.parquet"
"${SSH[@]}" "[ -f $R/x2cand_x2_hold.parquet ] || cp $A/e11x/res/x2cand_x2_hold.parquet $R/"
done_tags=()
for t in "$@"; do
  sz=$(tools/rclone size --json "gdrive:avito_s10_v2/slot_e12_$t.tar" 2> /dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('bytes', 0))" 2> /dev/null || echo 0)
  if [ "${sz:-0}" -lt 1000 ]; then echo "$t: slot empty - not finished"; continue; fi
  tools/rclone cat "gdrive:avito_s10_v2/slot_e12_$t.tar" | "${SSH[@]}" "cd $R && tar -xf - --wildcards 'e5_${t}_val*.parquet' 'e5_${t}_hold.parquet' 'result_${t}.json'" \
    && done_tags+=("$t") || echo "$t: transfer FAILED"
done
[ ${#done_tags[@]} -gt 0 ] || { echo "nothing finished yet"; exit 1; }
"${SSH[@]}" "df -h hub/ | tail -1; cd $A/judge && export ALT_H=$A/judge/H/ OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6
  $PY -I re/r77_inst.py $R ${done_tags[*]} 2>&1 | grep -E 'fit|Error' | cut -c12-"
fit=$("${SSH[@]}" "grep -h 'fit YES' $R/r77_inst.log | sed 's/^.*\] //; s/:.*//' | sort -u | tr '\n' ' '")
[ -n "$fit" ] || { echo "no fit network - the pool judge is not run"; exit 0; }
args=$(for t in $fit; do printf '%s=%s/e5_%s_{}.parquet ' "$t" "$R" "$t"; done)
"${SSH[@]}" "cd $A/judge && export ALT_H=$A/judge/H/ OMP_NUM_THREADS=6 POLARS_MAX_THREADS=6
  $PY -I re/r77_pool.py $A/e12/core $R/pool_$(echo $fit | tr ' ' '_') $args 2>&1 | grep -E 'member|#96 alone|HONEST|RULE' | cut -c12-"
