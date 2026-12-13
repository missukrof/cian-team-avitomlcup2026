#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
name="$1"; shift
files=()
for stem in "$@"; do
  for f in artifacts_nn_*/"${stem}"_val.parquet artifacts_nn_*/"${stem}"_test.parquet artifacts_nn_*/"${stem}"_log.json \
           artifacts_nn_*/"${stem}"_*_val.parquet artifacts_nn_*/"${stem}"_*_test.parquet \
           artifacts_nn_*/"${stem}".pt artifacts_nn_*/"${stem}"_*.pt; do
    [ -f "$f" ] && files+=("$f")
  done
done
for d in $(printf '%s\n' "${files[@]}" | grep '^artifacts_nn_' | cut -d/ -f1 | sort -u); do
  [ -f "$d/quantile_edges.npz" ] && files+=("$d/quantile_edges.npz")
done
[ -d logs ] && files+=(logs)
for d in artifacts_v1_full artifacts_v1_full_neg40 artifacts_v1_full_all; do [ -f "$d/experiments.csv" ] && files+=("$d/experiments.csv"); done
if [ ${#files[@]} -eq 0 ]; then echo "pack_results: nothing to pack for $*"; exit 1; fi
zip -qr "results_${name}.zip" "${files[@]}" && echo "packed results_${name}.zip ($(du -h "results_${name}.zip" | cut -f1)): ${#files[@]} entries"
