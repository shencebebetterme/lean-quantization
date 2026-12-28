#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake --wfail build
lake env lean -DwarningAsError=true tests/Laws.lean
lake env lean -DwarningAsError=true tests/Linear.lean
lake env lean -DwarningAsError=true tests/Pair.lean
lake env lean -DwarningAsError=true examples/litert/Laws.lean
lake env lean -DwarningAsError=true examples/litert/Proof.lean
lake env lean -DwarningAsError=true examples/litert/Sensitivity.lean
python3 examples/assignment/check.py
lake env lean -DwarningAsError=true examples/tosa/Half.lean
lake env lean -DwarningAsError=true tests/Axioms.lean
lake env lean -DwarningAsError=true examples/argmax/Rows.lean
lake env leanchecker Quantization Main FitMain
python3 tests/reference.py
python3 tests/probes.py
python3 tests/decisions.py
python3 tests/fit.py
