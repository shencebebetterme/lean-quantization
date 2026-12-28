#!/usr/bin/env bash
# No third-party Python packages, speech, model files, QEMU or oneDNN needed.
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
src=examples/asr/repair
dir="${ASR_REPAIR_REPLAY_DIR:-.work/asr/repair-replay}"
lake --wfail build Quantization.Pair.Head
for source in Optimal Transfer Activation; do
    lake env lean -DwarningAsError=true "$src/$source.lean"
done
python3 "$src/sanity.py"
python3 "$src/cert.py" --out "$dir/minimum" "$@"
python3 "$src/interaction.py" --out "$dir/interaction" "$@"
python3 "$src/guest_check.py"
python3 examples/asr/proof.py --evidence "$src/guest" --out "$dir/guest" "$@"
python3 "$src/cpu.py" --out "$dir/cpu" "$@"
python3 "$src/transfer.py" --out "$dir/transfer" "$@"
