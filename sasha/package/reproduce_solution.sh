#!/usr/bin/env bash
# ==============================================================================
# AvitoTech ML Cup 2026 — Team `cian` (#3 Private LB: 0.4035904 / Public: 0.4048762)
# Aleksandr Krasnykh Stack — Master Reproduction Script (100% relative paths)
#
# Modes:
#   ./reproduce_solution.sh --mode verify-stack     (Default, CPU: verifies all 42 .pt weights,
#                                                    rebuilds every pre-merge & post-merge family blend
#                                                    from the 45 packaged individual model submissions,
#                                                    and reconstructs byte-exact SUB2A & #3 SUB3_NO_XT)
#   ./reproduce_solution.sh --mode infer-weights    (CPU or GPU: loads all 42 .pt weights into the
#                                                    packaged model classes with strict=True, runs live
#                                                    forward-pass inference on val & test [--max-feeds N
#                                                    for fast CPU verification or 0 for full rebuild],
#                                                    and verifies r >= 0.9995 against packaged parquets)
#   ./reproduce_solution.sh --mode prep-data        (Builds cup3 binary arrays, pop6/pop14, X2(37), CF18/24)
#   ./reproduce_solution.sh --mode train-pre-merge  (Trains F7e, V2, V3_top3, F7L1x3, ALL11_3FAM, PE5_2seed)
#   ./reproduce_solution.sh --mode train-post-merge (Trains all 9 cross-pollinated PairEdge-V4-KFEAT59 models)
#   ./reproduce_solution.sh --mode full-pipeline    (Runs prep-data -> train-pre-merge -> train-post-merge -> verify-stack)
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ROOT/../.." && pwd)"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:-$REPO_ROOT/..}"
ARTIFACTS_ROOT="$(cd "$ARTIFACTS_ROOT" && pwd)"
PKG_ART="${SASHA_ART:-$ARTIFACTS_ROOT/sasha/package}"
if [[ ! -d "$PKG_ART/model_submissions" && -d "$ROOT/model_submissions" ]]; then
  PKG_ART="$ROOT"
fi
export ARTIFACTS_ROOT
MODE="verify-stack"
OUT_DIR="$ROOT/_repro_verified_out"
TEAM_BLOCKS_DIR="${TEAM_BLOCKS_DIR:-$PKG_ART/model_submissions/post_merge/team_external_blocks}"
MAX_FEEDS="${MAX_FEEDS:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --team-blocks-dir) TEAM_BLOCKS_DIR="$2"; shift 2 ;;
    --max-feeds) MAX_FEEDS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,21p' "${BASH_SOURCE[0]}"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

PY="${PY:-}"
if [[ -z "$PY" ]]; then
  for cand in \
    "$ROOT/.venv/bin/python" \
    "$ROOT/../.venv/bin/python" \
    "$ROOT/../avito_cup/.venv/bin/python" \
    "$ROOT/../../avito_cup/.venv/bin/python" \
    "$ROOT/../../../avito_cup/.venv/bin/python" \
    python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import numpy, polars" >/dev/null 2>&1; then
      PY="$cand"
      break
    fi
  done
fi
if [[ -z "$PY" ]]; then
  echo "ERROR: Python with numpy & polars not found. Install requirements.txt or set PY=path/to/python" >&2
  exit 1
fi
export PY

echo "=============================================================================="
echo " AvitoTech ML Cup 2026 Reproduction | MODE=$MODE"
echo "=============================================================================="

run_prep_data () {
  export DATA_ROOT="${DATA_ROOT:-$ROOT/data}"
  export RAW_DIR="${RAW_DIR:-$DATA_ROOT/competition}"
  export CUP3_DATA="${CUP3_DATA:-$DATA_ROOT/cup3}"
  export CUP3_POP="${CUP3_POP:-$DATA_ROOT/pop14}"
  export CUP3_POP6="${CUP3_POP6:-$DATA_ROOT/pop6}"
  echo ">>> [Prep 1/5] Building cup3 binary memmaps ($CUP3_DATA)..."
  "$PY" "$ROOT/pre_merge/src/prep/build_cup3.py"
  echo ">>> [Prep 2/5] Building causal pop14 & pop6 cross-feed statistics..."
  "$PY" "$ROOT/pre_merge/src/prep/pop.py" tables
  "$PY" "$ROOT/pre_merge/src/prep/pop.py" cnt train val test
  "$PY" "$ROOT/pre_merge/src/prep/pop.py" cv val test
  "$PY" "$ROOT/pre_merge/src/prep/pop_gpu.py" train
  echo ">>> [Prep 3/5] Building X2(37) forward density features..."
  "$PY" "$ROOT/pre_merge/src/prep/p72_x2_prep.py"
  echo ">>> [Prep 4/5] Aligning CF18 & CF24 (CF18 + istat6) to cup3 candidate order..."
  "$PY" "$ROOT/pre_merge/src/prep/align_cf_cup3.py"
  "$PY" "$ROOT/pre_merge/src/prep/align_cf_istat_cup3.py"
  echo ">>> [Prep 5/5] Building transductive candidate history-popularity bins (hpop 0..18)..."
  "$PY" "$ROOT/post_merge/src/prep/build_cand_hpop.py" --cup3-data "$CUP3_DATA" --out-dir "${HPOP_DIR:-$DATA_ROOT/hpop}"
}

run_train_pre_merge () {
  echo ">>> [Pre-Merge 0/5] Training V7N3 (7 Net2 arch=v8 models: nW1..nL11)..."
  bash "$ROOT/pre_merge/scripts/train_v7n3_all7.sh"
  echo ">>> [Pre-Merge 1/5] Training F7e (7 xdec models: s201..s216)..."
  bash "$ROOT/pre_merge/scripts/train_f7e_all7.sh"
  echo ">>> [Pre-Merge 2/5] Training V2 (3 d1113 warm-start models)..."
  bash "$ROOT/pre_merge/scripts/train_v2_d1113.sh"
  echo ">>> [Pre-Merge 3/5] Training V3_top3 (3 pop6+CF24 models: s801..s803)..."
  bash "$ROOT/pre_merge/scripts/train_v3_pop6_cf24.sh"
  echo ">>> [Pre-Merge 4/5] Training F7L1x3 (3 Lever-1 warm-start models) & ALL11_3FAM (PE6 + CUNET3 + PARETO2)..."
  bash "$ROOT/pre_merge/scripts/train_lever1_f7x3.sh"
  bash "$ROOT/pre_merge/scripts/train_all11_3fam.sh"
  echo ">>> [Pre-Merge 5/5] Training PE5_2seed (PairEdge-V5 s1701, s1702)..."
  bash "$ROOT/pre_merge/scripts/train_pe5_2seed.sh"
}

run_train_post_merge () {
  echo ">>> [Post-Merge] Training all 9 cross-pollinated PairEdge-V4-KFEAT59 models (s2501..s2509)..."
  bash "$ROOT/post_merge/scripts/train_kfeat59_9models.sh"
}

run_infer_weights () {
  "$PY" "$ROOT/scripts/infer_from_weights.py" \
    --pkg-root "$PKG_ART" \
    --out-dir "$OUT_DIR/inferred_models" \
    --max-feeds "$MAX_FEEDS"
}

run_verify_stack () {
  "$PY" "$ROOT/scripts/verify_and_rebuild_all.py" \
    --pkg-root "$PKG_ART" \
    --out-dir "$OUT_DIR" \
    --team-blocks-dir "$TEAM_BLOCKS_DIR"
}

case "$MODE" in
  verify-stack)     run_verify_stack ;;
  infer-weights)    run_infer_weights ;;
  prep-data)        run_prep_data ;;
  train-pre-merge)  run_train_pre_merge ;;
  train-post-merge) run_train_post_merge ;;
  full-pipeline)
    run_prep_data
    run_train_pre_merge
    run_train_post_merge
    run_verify_stack
    ;;
  *)
    echo "Unknown --mode '$MODE' (expected: verify-stack | infer-weights | prep-data | train-pre-merge | train-post-merge | full-pipeline)" >&2
    exit 1 ;;
esac
