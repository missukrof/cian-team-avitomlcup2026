#!/usr/bin/env bash
# Rebuild m1a_3pil_c46_zp9_sA11.parquet (Public 0.40451754) with Kirill's build_m1_m2_3pillar.py (paths only changed, see PATCH_vs_original.diff).
# The script reads its inputs in the original layout; here that layout is a folder of links to the artifacts stored in this repository.
#   AVITO_RAW=<competition data: val/ and test/ impressions, sample_submission.parquet> PY=<python with numpy, pandas, pyarrow> \
#     bash run_build_m1a.sh <out_dir>
# Writes m1a, m1b, m2a, m2b into <out_dir> (all 4 candidates of the original script) and compares m1a / m2a with the files of Kirill's package.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
ART="${ARTIFACTS_ROOT:-$REPO/..}"; ART="$(cd "$ART" && pwd)"   # [cian-team-avitomlcup2026] artifact store (model predictions); default: the parent of this repository
OUT="${1:?usage: run_build_m1a.sh <out_dir>}"
PY="${PY:-python3}"
: "${AVITO_RAW:?set AVITO_RAW to the competition data folder}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
VIEW="$OUT/_view"; rm -rf "$VIEW"; mkdir -p "$VIEW/handoff_1206" "$VIEW/share_c51b/parts" "$VIEW/agy_subs"
SP="$ART/sasha/package/model_submissions/pre_merge"
KP="$ART/kirill/package/model_submissions/pre_merge"
for f in sasha_FULL_ALL11_w490_PRELEAK_test sasha_FULL_ALL11_w490_FINAL_test sasha_FULL_ALL9_w420_PRELEAK_test sasha_FULL_ALL9_w420_FINAL_0403468_test; do
  ln -s "$SP/full_solo_submissions/$f.parquet" "$VIEW/handoff_1206/$f.parquet"; done
# optional: other ALL11 PRELEAK / FINAL files (e.g. rebuilt by sasha/november_foundation/rebuild_preleak.sh)
if [ -n "${ALL11_DIR:-}" ]; then for f in sasha_FULL_ALL11_w490_PRELEAK_test sasha_FULL_ALL11_w490_FINAL_test; do
  ln -sf "$ALL11_DIR/$f.parquet" "$VIEW/handoff_1206/$f.parquet"; done; fi
ln -s "$SP/family_blends/sasha_SOLO_NEURAL_ALL11_test.parquet" "$VIEW/handoff_1206/sasha_SOLO_NEURAL_ALL11_test.parquet"
for f in c51b_test c51b_zs_test; do ln -s "$KP/family_blends/$f.parquet" "$VIEW/share_c51b/$f.parquet"; done
for f in c46a_main_test c46a_zs_test zero_p9_v33_test f5corr_test anchor_test anchor_noleak_test; do
  ln -s "$KP/family_blends/$f.parquet" "$VIEW/share_c51b/parts/$f.parquet"; done
ln -s "$KP/full_solo_submissions/c51b_warmC_p9_v33_a45_fut116.parquet" "$VIEW/agy_subs/c51b_warmC_p9_v33_a45_fut116.parquet"
ln -s "$SP/legacy_foundation_blocks/x2_base_and_rules/train_items.parquet" "$VIEW/train_items.parquet"
M1A_VIEW="$VIEW" M1A_OUT="$OUT" AVITO_RAW="$AVITO_RAW" "$PY" -B -I "$HERE/build_m1_m2_3pillar.py" 2>&1 | tee "$OUT/build_m1a.log"
CMP="$REPO/team_stack/compare_submission.py"
"$PY" -B -I "$CMP" "$OUT/m1a_3pil_c46_zp9_sA11.parquet" "$ART/kirill/package/model_submissions/post_merge/team_stacks_kirill/m1a_3pil_c46_zp9_sA11.parquet" | tee "$OUT/compare_m1a.json"
"$PY" -B -I "$CMP" "$OUT/m2a_zs_3pil_c46zs_zp9_sA11.parquet" "$ART/kirill/package/model_submissions/post_merge/team_stacks_kirill/m2a_zs_3pil_c46zs_zp9_sA11.parquet" | tee "$OUT/compare_m2a.json" || true
