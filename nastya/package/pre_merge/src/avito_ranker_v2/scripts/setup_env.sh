#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v uv > /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version
uv venv --clear --python 3.11 .venv
PY=.venv/bin/python

if [ -z "${TORCH_CUDA:-}" ] && command -v nvidia-smi > /dev/null; then
  V=$(nvidia-smi | grep -o "CUDA Version: [0-9]*\.[0-9]*" | awk '{print $3}')
  n=$(( ${V%.*} * 10 + ${V#*.} ))
  if   [ "$n" -ge 128 ]; then TORCH_CUDA=cu128
  elif [ "$n" -ge 126 ]; then TORCH_CUDA=cu126
  elif [ "$n" -ge 124 ]; then TORCH_CUDA=cu124
  elif [ "$n" -ge 121 ]; then TORCH_CUDA=cu121
  elif [ "$n" -ge 118 ]; then TORCH_CUDA=cu118
  else echo "the driver supports CUDA $V only — too old for torch >= 2.4"; exit 1; fi
  echo "driver supports CUDA $V -> torch from https://download.pytorch.org/whl/$TORCH_CUDA"
fi
if [ -n "${TORCH_CUDA:-}" ]; then
  uv pip install --python "$PY" torch --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
else
  uv pip install --python "$PY" "torch>=2.4"
fi

uv pip install --python "$PY" --no-deps -e .
DEPS=$("$PY" - <<'EOF'
import tomllib
p = tomllib.load(open("pyproject.toml", "rb"))["project"]
deps = p["dependencies"] + p["optional-dependencies"]["dev"]
print("\n".join(d for d in deps if not d.replace(" ", "").startswith("torch")))
EOF
)
uv pip install --python "$PY" $DEPS

"$PY" - <<EOF
import sys, torch
print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}, cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print("GPU", torch.cuda.get_device_name(0))
elif "${TORCH_CUDA:-}":
    sys.exit("CUDA is not available with this torch build — check nvidia-smi and TORCH_CUDA")
EOF
.venv/bin/pytest -q
echo "environment ready: .venv/bin/avito-ranker-v2"
