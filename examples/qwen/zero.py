#!/usr/bin/env python3
"""Generate and independently check two Qwen i32 dot theorems from the captured bytes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
from linear_replay import replay_module

WITNESS = {
    "column62": "46036c7abf7ed5c1fdc4e05e92bae64a26f04cb246e4638949154720f7a98078",
    "row16": "afe4e06959aef11254ab66f1716f9533c86f7625bbd784f98955f50c583badb5",
    "row25": "ed40ef5b9cf6ac32a689b2462a5ce704189f9ec5ce2d69511e2215903362b4aa",
}


def source(out):
    defs = []
    for name, expected in WITNESS.items():
        data = (out/f"{name}.bin").read_bytes()
        if len(data) != 4864 or sha256(data).hexdigest() != expected:
            raise ValueError(f"{name}: not the captured input of the specified run")
        defs.append(f"def {name} : Nat := 0x{data[::-1].hex()}")

    return """import Quantization.Pair.Zero
open Quantization.Pair Packed
set_option maxRecDepth 50000
set_option maxHeartbeats 20000000

namespace QwenPrefill
""" + "\n".join(defs) + """

/-- Pair 1123 is the only vulnerable pair. Real zero in both lanes
    contributes 1134 to the i32 dot after zero-point compensation. -/
def Witness (a : Nat) (e r : Int) : Prop :=
  Claim 2432 a column62 253 e r ∧
  exposed (blocks 2432 a column62) = [⟨253,253,-7,-127⟩]

def AtPair (a : Nat) : Prop :=
  (blocks 2432 a column62)[1123]? = some ⟨253,253,-7,-127⟩

theorem prefill :
    (Witness row16 2 1136 ∧ AtPair row16) ∧
    (Witness row25 6 1140 ∧ AtPair row25) ∧
    zeroContribution 253 (-7) (-127) = 1134 := by
  unfold Witness AtPair
  refine ⟨⟨?_, by decide +kernel⟩, ⟨?_, by decide +kernel⟩, by decide⟩
  all_goals apply verify_single <;> decide +kernel

end QwenPrefill
"""


def run(out, path):
    path.mkdir(exist_ok=True, parents=True)
    text = source(out)
    module = "Captured"
    file = path/f"{module}.lean"
    file.write_text(text, encoding="utf-8")
    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.Zero"],
                   check=True, cwd=ROOT, stdout=sys.stderr)
    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "-s65536",
                    f"--root={path}", "-o", path/f"{module}.olean", file], check=True, cwd=ROOT)
    proof = replay_module(module, "QwenPrefill.prefill", path)
    return dict(**proof, source_sha256=sha256(text.encode()).hexdigest(),
                inputs=WITNESS, zero_point=253, column=62, pair=1123, weights=[-7, -127],
                reference=[2, 6], direct=[1136, 1140])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Qwen run directory after diagnose")
    parser.add_argument("--keep", type=Path, help="new local directory for the weight-bearing proof")
    args = parser.parse_args()
    if args.keep:
        args.keep.mkdir(exist_ok=False, parents=True)
        result = run(args.output, args.keep.resolve())
    else:
        with tempfile.TemporaryDirectory() as path:
            result = run(args.output, Path(path))
    summary = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    (args.output/"zero.json").write_text(summary+"\n", encoding="utf-8")
    print(summary)
