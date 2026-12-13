#!/usr/bin/env bash
# Team cian, Avito ML Cup 2026: rebuild and check the two final submissions and the blocks they are made of.
# Code lives in this repository; model predictions, weights and the submitted files live in the ARTIFACT STORE
# (README.md, section 3): ARTIFACTS_ROOT points to its root (the folder that holds sasha/, kirill/, nastya/, submissions/).
# Default: the parent folder of this repository (`..`).
#
#   ARTIFACTS_ROOT=.. AVITO_RAW=data/competition PY=python3 bash reproduce.sh <mode> [out_dir]   (out_dir default: ./_repro_out/<mode>)
#
# Modes (all CPU):
#   final        SUB2A and SUB3_NO_XT from the blocks as the authors delivered them; byte check against the submitted files (~1 min)
#   m1a          m1a_3pil_c46_zp9_sA11 from Kirill's c46a / zero_p9 and Sasha's ALL11 + leak rules on raw val/test (~10 min, AVITO_RAW)
#   preleak      sasha_FULL_ALL11_w490_PRELEAK / FINAL from 20 November nets + November and December blocks       (~5 min, AVITO_RAW)
#   n_final      Nastya's N_final (final6 stacker on team folds) from the scores of its 18 member models          (~3 min)
#   sasha        Sasha's own check: family blends from 45 individual models, .pt md5, SUB2A / SUB3_NO_XT           (~1 min)
#   kirill       Kirill's own check: zero_p9_v33, ens_k3 -> c46a, c51b_fut116 from individual models, .pt md5      (~1 min)
#   b96          b96 input of N_final from the scores of the #96 members, form #89 and the FM layer (main-branch code)  (~3 min, AVITO_RAW)
#   chain        SUB2A and SUB3_NO_XT from the blocks rebuilt by the modes m1a, preleak, n_final (run them first)
#   all          final, sasha, kirill, preleak, m1a, n_final, b96, chain
#
# Interpreters (environment variables, default python3; packages per interpreter: README.md, section 3 and requirements.txt):
#   PY        numpy 1.26.4, polars 1.14.0, click                 — team stack, Sasha's scripts   (polars 1.14.0 gives byte-identical parquet)
#   PY_TORCH  numpy 1.26.4, polars 1.14.0, scipy, torch          — N_final, b96
#   PY_ARROW  numpy, pandas, pyarrow, polars                     — m1a builder (pyarrow / pandas), Kirill's check
#   AVITO_RAW folder of the competition data (train/ val/ test/ impressions, sample_submission.parquet); default data/competition
#
# Modes b96 (the main-branch mirror with its artifact caches) and the self-checks sasha / kirill read everything from the store;
# the other modes run the code of this repository on the store's files.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1   # do not write .pyc into the packages
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ART="${ARTIFACTS_ROOT:-$ROOT/..}"; ART="$(cd "$ART" && pwd)"
export ARTIFACTS_ROOT="$ART"
MODE="${1:-final}"
OUT="${2:-$ROOT/_repro_out/$MODE}"
PY="${PY:-python3}"
PY_TORCH="${PY_TORCH:-python3}"
PY_ARROW="${PY_ARROW:-python3}"
AVITO_RAW="${AVITO_RAW:-$ROOT/data/competition}"
export AVITO_RAW
SUBS="$ART/submissions"
F2A=SUB2A_m1a_3auth_KP06_Nf045_c51b045_exactleak.parquet
F3=SUB3_NO_XT_LPM15_PE5_exactleak.parquet
[ -d "$ART/sasha/package/model_submissions" ] || { echo "ARTIFACTS_ROOT=$ART does not hold the artifact store (sasha/package/model_submissions missing)" >&2; exit 2; }

compare_final () {  # $1 = folder with rebuilt SUB2A / SUB3_NO_XT
  for f in $F2A $F3; do "$PY" -B -I "$ROOT/team_stack/compare_submission.py" "$1/$f" "$SUBS/$f" | tee "$1/compare_${f%.parquet}.json"; done
}

run () {
  local m="$1" o="$2"; mkdir -p "$o"
  case "$m" in
    final)
      "$PY" -B -I "$ROOT/team_stack/build_final_submissions.py" --repo "$ART" --out "$o"
      compare_final "$o" ;;
    m1a)
      PY="$PY_ARROW" bash "$ROOT/team_stack/m1a/run_build_m1a.sh" "$o" ;;
    preleak)
      PY="$PY" bash "$ROOT/sasha/november_foundation/rebuild_preleak.sh" "$o" ;;
    b96)
      PY="$PY_TORCH" bash "$ROOT/nastya/package/pre_merge/main_branch/run_export_b96.sh" "$o" ;;
    n_final)
      PY="$PY_TORCH" bash "$ROOT/nastya/package/post_merge/src/stack/n_final/run_build_n_final.sh" "$o" ;;
    sasha)
      (cd "$ROOT/sasha/package" && "$PY" -B -I scripts/verify_and_rebuild_all.py --pkg-root "$ART/sasha/package" --out-dir "$o") 2>&1 | tee "$o/verify.log" ;;
    kirill)
      (cd "$ROOT/kirill/package" && PYTHONPATH="$ROOT/kirill/package/pre_merge/src" "$PY_ARROW" scripts/verify_stack.py \
        --root "$ART/kirill/package" --code-root "$ROOT/kirill/package" --out-dir "$o/_repro_verified_out") 2>&1 | tee "$o/verify.log" ;;
    chain)
      local B="$ROOT/_repro_out"
      "$PY" -B -I "$ROOT/team_stack/build_final_submissions.py" --repo "$ART" --out "$o" \
        --block m1a="$B/m1a/m1a_3pil_c46_zp9_sA11.parquet" \
        --block sasha_ALL11_PRELEAK="$B/preleak/sasha_FULL_ALL11_w490_PRELEAK_test.parquet" \
        --block N_final="$B/n_final/final_test.parquet"
      compare_final "$o" ;;
    *) echo "unknown mode $m" >&2; exit 2 ;;
  esac
}

if [ "$MODE" = all ]; then
  for m in final sasha kirill preleak m1a n_final b96 chain; do run "$m" "$ROOT/_repro_out/$m"; done
else
  run "$MODE" "$OUT"
fi
