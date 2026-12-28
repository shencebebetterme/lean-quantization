#!/usr/bin/env bash
# Offline unit tests and replay of published scores. Only the validation data is needed.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
export LEAN_NUM_THREADS=${LEAN_NUM_THREADS:-4}
for suite in test test_kernel test_interventions test_compact; do
  python "$here/$suite.py"
done
for experiment in run localize pair context deploy signed threshold; do
  python "$here/$experiment.py" replay "$@"
done
