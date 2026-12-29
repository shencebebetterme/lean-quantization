#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lake --wfail build
python3 tests/models.py
python3 tests/linear_models.py
python3 examples/avx2/test.py
python3 examples/deploy/test.py
python3 examples/divmul/check.py --live
(
  probe_work=$(mktemp -d)
  trap 'rm -rf -- "$probe_work"' EXIT
  python3 examples/census/run.py --output "$probe_work/diagnostics"
)
python3 examples/onednn/test.py
python3 tests/lowering.py
python3 tests/measured.py
# The native serializer repeats its version notice for every FlatBuffer.
stdbuf -oL python3 -u scripts/compare_backends.py | awk '
  /^WARNING: Different TOSA spec in flatbuffer and serializer versions detected/ && seen[$0]++ { next }
  { print }
'
python3 examples/argmax/check.py
python3 tests/classifier.py
python3 tests/axis_backends.py
