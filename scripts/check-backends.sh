#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lake --wfail build
python3 tests/models.py
python3 scripts/compare_backends.py
