#!/usr/bin/env bash
# Explicit Python entry point; it does not choose or automatically launch a stage.
set -euo pipefail
: "${AVITO_TRAINING_ENV:?Set AVITO_TRAINING_ENV to the prepared environment path}"
export PYTHONNOUSERSITE=1
exec "$AVITO_TRAINING_ENV/bin/python" -I "$@"
