#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="verify-stack"
OUT_DIR="${OUT_DIR:-$ROOT/_repro_verified_out}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) echo "Usage: ./reproduce_solution.sh --mode verify-stack|b96|final6|n-final|list-models|train-pre-merge|train-post-merge|check-code"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done
PY_TORCH="${PY_TORCH:-python3}"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:-$ROOT/../../..}"
ARTIFACTS_ROOT="$(cd "$ARTIFACTS_ROOT" && pwd)"
PKG_ART="${NASTYA_ART:-$ARTIFACTS_ROOT/nastya/package}"
NASTYA_ART="$PKG_ART"; export ARTIFACTS_ROOT NASTYA_ART
AVITO_RAW="${AVITO_RAW:-$ARTIFACTS_ROOT/data/competition}"
export AVITO_RAW
CODE_REPO="$(cd "$ROOT/../.." && pwd)"
TEAM="$ARTIFACTS_ROOT"
mkdir -p "$OUT_DIR"

echo "=============================================================================="
echo " Solution package | MODE=$MODE | OUT=$OUT_DIR"
echo "=============================================================================="

run_verify_manifest () {
  "$PY_TORCH" -B -I "$ROOT/scripts/verify_and_rebuild_all.py" --pkg-root "$ROOT" --artifacts-root "$ARTIFACTS_ROOT" --check-only
}
run_b96 () {
  PY="$PY_TORCH" bash "$ROOT/pre_merge/main_branch/run_export_b96.sh" "$OUT_DIR/b96" 2>&1 | tee "$OUT_DIR/b96.log"
}
run_final6 () {
  (cd "$ROOT/pre_merge/best-solution" && PY="$PY_TORCH" bash run_all.sh) 2>&1 | tee "$OUT_DIR/final6_run_all.log"
}
run_n_final () {
  PY="$PY_TORCH" bash "$ROOT/post_merge/src/stack/n_final/run_build_n_final.sh" "$OUT_DIR/n_final" 2>&1 | tee "$OUT_DIR/n_final.log"
}
run_team_chain () {
  if [[ -f "$CODE_REPO/team_stack/build_final_submissions.py" && -f "$OUT_DIR/n_final/final_test.parquet" ]]; then
    echo ">>> Rebuilding SUB2A / SUB3_NO_XT with the rebuilt N_final (team_stack/build_final_submissions.py)"
    "$PY_TORCH" -B -I "$CODE_REPO/team_stack/build_final_submissions.py" --repo "$TEAM" --out "$OUT_DIR/team_chain" \
        --block N_final="$OUT_DIR/n_final/final_test.parquet" 2>&1 | tee "$OUT_DIR/team_chain.log"
  else
    echo ">>> [SKIP] team repository or rebuilt N_final not found; team chain not run"
  fi
}

case "$MODE" in
  verify-stack)
    run_verify_manifest
    run_b96
    run_n_final
    run_team_chain
    echo "VERIFY_STACK_DONE out=$OUT_DIR (see *.log and compare_*.json there)" ;;
  b96)      run_b96 ;;
  final6)   run_final6 ;;
  n-final)  run_n_final ;;
  list-models)
    cat "$ROOT/pre_merge/configs/MODEL_CONFIGS_INDEX.md" ;;
  train-pre-merge)
    cat <<EOF
Training of the 18 member models of final6 (GPU; see pre_merge/best-solution/docs/MODELS.md, section 2):
  b96 (#96 members e7v3 / s9 / e7_dro / e9, form #89 family, FM layer):
      pre_merge/src/avito_ranker_v8/scripts/run_e4.sh <arm> <seed> + pre_merge/variants/e10/avito_ranker_v8_e10.patch   (arms e7v3, e7_dro, e9, s9, ...)
      pre_merge/src/avito_ranker: avito-ranker fm-train / fm-score   (avito_ranker/future_model.py; variant: pre_merge/variants/fm_57ce2e4)
      export: pre_merge/main_branch/run_export_b96.sh
  f5t2:      pre_merge/best-solution/training/alt-branch/f5t2/train_f5t2.py 6 ; write_f5t2_files.py 0.2
  e10j80:    pre_merge/best-solution/training/main-branch/e10/run_e10.sh           (preset e10, seed 80; library: pre_merge/src/avito_ranker_v8 + variants/e10 patch)
  e11j82:    pre_merge/best-solution/training/main-branch/e11/run_e11.sh           (preset e11, seed 82, Colab; library: pre_merge/src/avito_ranker_v8)
  ln_all6:   python -m ln.train (pre_merge/src/ln/side_h100.sh, side7_chain.sh), ln/to_delivery.py   (best-solution variant: pre_merge/variants/best_solution/ln_best_solution.patch)
  e5_ns_T1:  pre_merge/best-solution/training/alt-branch/e8ns/build_teacher.py ; run_ns.sh (tdft.py e8_s80 --out ns_T1 --k 3 --epochs 4 --lr 5e-5)
  recipes_0400 = pre_merge/src/recipes_0400 (best-solution variant: pre_merge/variants/best_solution/recipes_0400_best_solution.patch)
  r1_joint / r1_xdec:   python -m recipes_0400.r1_unified_fusion.train_r1   (ssh_a100_scenario1.sh, ssh_a100_server2_r1_xdec.sh)
  r2_cf_full:           python -m recipes_0400.r2_deep_cf.train_r2          (ssh_a100_server2_r3_r2.sh)
  r3_debiased:          python -m recipes_0400.r3_debiased_top3.train_r3
  joint_v2 / xdec_v2 / hstu_rf: python -m recipes_0400.v2_0406.train_v2     (deploy_a100.sh, deploy_h100.sh, colab_v2.sh); export_best_v2.py
Stores: pre_merge/src/avito_ranker_v2: avito-ranker-v2 build-train / build-store ; domain table: python -m recipes_0400.common.prepare_dom
GPU training is not bit-reproducible; byte-exact reproduction starts from the saved scores ($NASTYA_ART/pre_merge/best-solution/inputs/scores).
EOF
    ;;
  train-post-merge)
    cat <<EOF
Post-merge work (relative to $ROOT):
  1. N_final stacker block:         post_merge/src/stack/n_final/run_build_n_final.sh <out>
  2. PRISM Phase 0 / 1:             research/prism/prism_phase0/code/README.md ; research/prism/prism_phase1/code/run_phase1_pipeline.sh
  3. Additional model configs:      post_merge/model_library/avito_models_nastya/README.md
EOF
    ;;
  check-code)
    "$PY_TORCH" -B -m compileall -q "$ROOT/pre_merge/best-solution/src" "$ROOT/pre_merge/best-solution/pipeline" \
        "$ROOT/post_merge/src" "$ROOT/scripts" "$ROOT/research/prism/prism_phase0/code" "$ROOT/research/prism/prism_phase1/code" && echo "COMPILEALL_PASS" ;;
  *) echo "Unknown --mode '$MODE'" >&2; exit 1 ;;
esac
