#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake --wfail build
lake env lean -DwarningAsError=true tests/Laws.lean
lake env lean -DwarningAsError=true tests/Linear.lean
lake env lean -DwarningAsError=true tests/Pair.lean
lake env lean -DwarningAsError=true tests/Serving.lean
python3 tests/serving.py
lake env lean -DwarningAsError=true examples/litert/Laws.lean
lake env lean -DwarningAsError=true examples/litert/Proof.lean
lake env lean -DwarningAsError=true examples/litert/Sensitivity.lean
lake env lean -DwarningAsError=true examples/onednn/Replay.lean
lake env lean -DwarningAsError=true examples/onednn/Blocking.lean
lake env lean -DwarningAsError=true examples/onednn/Accumulator.lean
lake env lean -DwarningAsError=true examples/onednn/Fold.lean
lake env lean -DwarningAsError=true examples/onednn/Threshold.lean
lake env lean -DwarningAsError=true examples/onednn/ChoiceScope.lean
python3 examples/litert/refresh.py
python3 examples/litert/replay_proofs.py
python3 examples/scores/check.py
python3 examples/assignment/check.py
python3 examples/assignment/replay_examples.py
lake env lean -DwarningAsError=true examples/tosa/Half.lean
lake env lean -DwarningAsError=true tests/Axioms.lean
lake env lean -DwarningAsError=true examples/argmax/Rows.lean
lake env lean -DwarningAsError=true examples/arc/Example.lean
lake env lean -DwarningAsError=true examples/arc/Policy.lean
python3 examples/arc/test.py
lake env lean -DwarningAsError=true examples/reciprocal/HalfPeak.lean
python3 -S examples/reciprocal/check.py
python3 examples/census/test.py
lake env leanchecker Quantization Main FitMain HeadMain OrderMain ZeroMain ServingMain
python3 tests/reference.py
python3 tests/probes.py
python3 tests/decisions.py
python3 tests/fit.py
python3 -S tests/measured_replay.py
python3 tests/head.py
python3 tests/order.py
lake env lean --trust=0 -DwarningAsError=true tests/QAxis.lean
python3 -S tests/axis_replay.py
python3 -S tests/axis_pair.py
