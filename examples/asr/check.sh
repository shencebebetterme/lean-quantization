#!/usr/bin/env bash
# No models, audio, external Python packages or custom CPU kernels required.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake --wfail build Quantization.Greedy Quantization.Pair.Scalar
for source in Edit Mask Cell; do
    lake env lean -DwarningAsError=true "examples/asr/$source.lean"
done
python3 examples/asr/test.py
python3 examples/asr/evidence.py
for table in cell-evidence evidence cross-evidence; do
    python3 examples/asr/proof.py --evidence "examples/asr/$table" \
        --out "${ASR_REPLAY_DIR:-.work/asr/replay}/$table" "$@"
done
