#!/usr/bin/env bash
set -euo pipefail
judge=$(cd "$(dirname "$0")" && pwd)/judge.py
cd ${ARTIFACTS_ROOT:-..}/nastya/package/pre_merge/main_branch/hack
SSH=(ssh -o ConnectTimeout=20 -o BatchMode=yes "${JH_HOST:?set JH_HOST}")
A=${WORK_ROOT:-.}/alt_2026-11-27; R=$A/top3/res; PY=${PY_TORCH:-python3}
"${SSH[@]}" "mkdir -p $R"
args=()
for tag in "$@"; do
  [[ "$tag" =~ ^[a-z][a-z0-9_]+$ ]] || exit 2
  base="gdrive:avito_s10_v2/slot_top3_$tag.tar"
  bytes=$(tools/rclone size --json "$base" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("bytes",0))')
  [ "$bytes" -gt 1000 ] || { echo "$tag: empty slot"; continue; }
  tools/rclone cat "$base.sha256" > "${TMP_ROOT:-tmp}/slot_top3_$tag.sha256"
  want=$(cut -d' ' -f1 "${TMP_ROOT:-tmp}/slot_top3_$tag.sha256")
  tools/rclone cat "$base" | "${SSH[@]}" "cat > $R/$tag.tar"
  got=$("${SSH[@]}" "sha256sum $R/$tag.tar | cut -d' ' -f1")
  [ "$want" = "$got" ] || { echo "$tag: checksum mismatch"; exit 2; }
  "${SSH[@]}" "cd $R && tar -xf $tag.tar --wildcards 'e5_${tag}_*.parquet' 'e5c_${tag}_*.parquet' 'e5j_${tag}_*.parquet' 'result_${tag}.json'"
  args+=("$tag=$R/e5_${tag}_{}.parquet")
done
[ ${#args[@]} -gt 0 ] || { echo "no finished arms"; exit 1; }
"${SSH[@]}" "cd $A/judge && export ALT_H=$A/judge/H/ OMP_NUM_THREADS=8 POLARS_MAX_THREADS=8; $PY -I - $R/judge ${args[*]}" < "$judge"

