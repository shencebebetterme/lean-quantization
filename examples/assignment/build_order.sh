#!/usr/bin/env bash
# Standalone native verifier, usable without changing the project's default targets.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
workspace=$(mktemp -d)
trap 'rm -rf -- "$workspace"' EXIT
archive=$(lake --wfail query Quantization:static)
object=$(lake --wfail query Quantization.Pair.OrderDual:o)
cover=$(lake --wfail query Quantization.Pair.OrderCover:o)
clauses=$(lake --wfail query Quantization.Pair.OrderClauses:o)
lake env lean --root=examples/assignment -DwarningAsError=true \
  -c "$workspace/ZeroMain.c" examples/assignment/ZeroMain.lean
lake env leanc -O3 "$workspace/ZeroMain.c" "$clauses" "$cover" "$object" "$archive" -o "$workspace/qorderdual"
mkdir -p .lake/build/bin
mv "$workspace/qorderdual" .lake/build/bin/qorderdual
