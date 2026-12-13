#!/usr/bin/env bash
set -euo pipefail
cd work/fresh7_1120
touch src/q7.hold
exec bash src/matching/run2.sh full2 retrieval deep
