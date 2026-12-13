#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/../.." && pwd)"
ARTIFACTS_ROOT="${ARTIFACTS_ROOT:-$REPO_ROOT/..}"
ARTIFACTS_ROOT="$(cd "$ARTIFACTS_ROOT" && pwd)"
PKG_ART="${KIRILL_ART:-$ARTIFACTS_ROOT/kirill/package}"
if [[ ! -d "$PKG_ART/model_submissions" && -d "$ROOT_DIR/model_submissions" ]]; then
  PKG_ART="$ROOT_DIR"
fi
export ARTIFACTS_ROOT
MODE="verify-stack"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/_repro_verified_out}"
DATA_DIR=""
WORK_DIR=""
PYTHON_BIN="${PYTHON_BIN:-}"

usage() {
  cat <<'EOF'
Usage: ./reproduce_solution.sh --mode <MODE> [options]

Modes:
  verify-stack      Autonomous CPU check (~25-45s, 0 external mounts):
                    checks MD5 of saved weights, rebuilds zero_p9_v33, c46a,
                    c51b_warmC_p9_v33_a45_fut116 & c51b_zs from individual
                    model predictions into ./_repro_verified_out/, verifies
                    STACK_MANIFEST.json and the 328-stage raw-data graph.
  list-stages       Print the full 328-stage pipeline from raw competition data.
  prep-data         Initialize work dir and print CPU feature-prep stages.
                    Requires: --data <competition_dir> --work <work_dir>
  train-pre-merge   Print/launch pre-merge GPU training stages (avito_repro.stages).
                    Requires: --work <work_dir>
  train-post-merge  Show exact post-merge commands (export, PRISM 16D, M1A/M3A, Cross4/CrossZero3/W2A).
  check-code        Run code-only audit (if inside Git repo) and syntax check.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:?}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?}"; shift 2 ;;
    --data) DATA_DIR="${2:?}"; shift 2 ;;
    --work) WORK_DIR="${2:?}"; shift 2 ;;
    --python) PYTHON_BIN="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  elif [[ -x "work/fresh12_1126/ranker/env/bin/python" ]]; then
    PYTHON_BIN="work/fresh12_1126/ranker/env/bin/python"
  elif [[ -x "/opt/conda/bin/python" ]]; then
    PYTHON_BIN="/opt/conda/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

if [[ -d "$ROOT_DIR/pre_merge/src" ]]; then
  CODE_ROOT="$ROOT_DIR/pre_merge"
else
  CODE_ROOT="$ROOT_DIR"
fi

export PYTHONPATH="$CODE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

case "$MODE" in
  verify-stack)
    VERIFY_SCRIPT="$ROOT_DIR/scripts/verify_stack.py"
    "$PYTHON_BIN" "$VERIFY_SCRIPT" --root "$PKG_ART" --code-root "$ROOT_DIR" --out-dir "$OUT_DIR"
    ;;
  list-stages)
    "$PYTHON_BIN" -m avito_repro.stages list \
      --mix "$CODE_ROOT/configs/final/c51b_warmC_p9_v33_a45_fut116.json" \
      --work "${WORK_DIR:-work/tmp/avito_work}"
    ;;
  prep-data)
    [[ -n "$DATA_DIR" && -n "$WORK_DIR" ]] || {
      echo "ERROR: --mode prep-data requires --data <competition_dir> --work <work_dir>" >&2
      exit 2
    }
    "$PYTHON_BIN" -m avito_repro.stages setup --data "$DATA_DIR" --work "$WORK_DIR"
    echo "Work dir initialized at $WORK_DIR. Run CPU stages via:"
    echo "  $PYTHON_BIN -m avito_repro.stages list --mix $CODE_ROOT/configs/final/c51b_warmC_p9_v33_a45_fut116.json --work $WORK_DIR"
    ;;
  train-pre-merge)
    [[ -n "$WORK_DIR" ]] || {
      echo "ERROR: --mode train-pre-merge requires --work <work_dir>" >&2
      exit 2
    }
    echo "To run all 328 stages from raw data (full multi-day GPU pipeline):"
    echo "  PYTHONPATH=$CODE_ROOT/src $PYTHON_BIN -m avito_repro.stages run \\"
    echo "    --mix $CODE_ROOT/configs/final/c51b_warmC_p9_v33_a45_fut116.json \\"
    echo "    --work $WORK_DIR --all"
    ;;
  train-post-merge)
    PM_DIR="$ROOT_DIR/post_merge"
    [[ -d "$PM_DIR/src" ]] && PM_SRC="$PM_DIR/src" || PM_SRC="$PM_DIR"
    cat <<EOF
Post-merge pipeline scripts (relative to $ROOT_DIR):
  1. Export c51b hmatch scores & 69 parts:
       $PYTHON_BIN $PM_SRC/export/share_c51b.py
       $PYTHON_BIN $PM_SRC/export/apply_rule_future_feed.py --help
  2. Export aligned ab23 cross-features:
       $PYTHON_BIN $PM_SRC/export/build_ab23_cross_cache.py
  3. Build PRISM 16D orthogonal projection (used in V8):
       $PYTHON_BIN $PM_SRC/export/build_and_audit_prism.py
  4. Build 3-pillar base team stacks (M1A = 0.4045175 LB, M3A = 0.4044314 LB):
       $PYTHON_BIN $PM_SRC/stack/build_m1_m2_3pillar.py
       $PYTHON_BIN $PM_SRC/stack/build_m3_joint2.py
  5. Optional post-merge cross-models (Cross4 / CrossZero3 / W2A_POOL4):
       $PM_SRC/cross_models/
EOF
    ;;
  check-code)
    if [[ -d "$ROOT_DIR/.git" && -f "$ROOT_DIR/scripts/check_code_only.py" ]]; then
      "$PYTHON_BIN" "$ROOT_DIR/scripts/check_code_only.py"
    else
      echo "Not a git checkout; running syntax check on Python sources..."
      "$PYTHON_BIN" -m compileall -q "$CODE_ROOT/src"
      echo "COMPILEALL_PASS"
    fi
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    usage
    exit 2
    ;;
esac
