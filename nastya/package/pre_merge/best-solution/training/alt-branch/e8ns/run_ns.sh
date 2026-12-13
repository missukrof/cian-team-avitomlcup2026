#!/usr/bin/env bash
set -uo pipefail
H=${WORK_ROOT:-.}/hack; G=$H/alt_2026-11-25/e8ns
. "$H/e4age_2026-11-20/env.sh"
REPO_PKG=${REPO_PKG:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}
if [ ! -d "$H/e10_2026-11-24/avito-ranker-v8" ]; then
  mkdir -p "$H/e10_2026-11-24" && cp -r "$REPO_PKG/pre_merge/src/avito_ranker_v8" "$H/e10_2026-11-24/avito-ranker-v8" \
    && patch -s -p1 -d "$H/e10_2026-11-24/avito-ranker-v8" < "$REPO_PKG/pre_merge/variants/e10/avito_ranker_v8_e10.patch" || exit 1
fi
export V2_ART=$G/art PYTHONPATH=$H/e10_2026-11-24/avito-ranker-v8:$PYTHONPATH
cd "$G" || exit 1
say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$G/ns_driver.log"; }
for T in ${ARMS:-T1 T0}; do
  out=ns_${T}${TAG:-}
  [ -f "$V2_ART/tdft_$out.json" ] && { say "NS $out already done"; continue; }
  B=${BUDGET:-24000}; ok=0
  for try in 1 2 3; do
    say "NS START $out (K ${K:-3}, epochs ${EPOCHS:-4}, lr ${LR:-5e-5}, budget $B)"
    if "$PYTHON" tdft.py e8_s80 --out "$out" --teacher_val "teacher/${T}_val.parquet" --teacher_test "teacher/${T}_test.parquet" --k "${K:-3}" \
         --epochs "${EPOCHS:-4}" --lr "${LR:-5e-5}" --budget "$B" --score_budget "$B" --workers 4 >> "ns_$out.log" 2>&1; then ok=1; break; fi
    grep -q "out of memory" "ns_$out.log" || break
    B=$((B / 2)); say "NS $out: CUDA out of memory - retry with budget $B (finished folds are kept)"
  done
  [ "$ok" = 1 ] || { say "NS FAILED: $out, see ns_$out.log"; exit 4; }
  say "NS DONE $out: $(grep -h 'fold ' "ns_$out.log" | tail -1 | cut -c1-160)"
done
say "NS ALL DONE"
