"""Emit direct hexadecimal word literals and run the Lean kernel, optionally Nanoda."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from sst2 import HERE, N, ROOT, validate

sys.path.insert(1, str(ROOT / "scripts"))


def packed(values):
    words = np.asarray(values, dtype="<u4")
    validate(words.shape == (N,), "expected a column of exactly 872 words")
    # Small literals keep decimal conversion in leanexport inexpensive.
    chunks = [f"0x{int.from_bytes(words[i:i+64].tobytes(), 'little'):x}"
              for i in range(0, N, 64)]
    result = chunks[-1]
    for c in chunks[-2::-1]:
        result = f"({c} + ({result} <<< 2048))"
    return result


def source(labels, scores, pairs):
    text = (HERE / "Logits.lean").read_text(encoding="utf-8")
    lines = [text, "namespace SST2.Capture", "open Quantization.Linear.Radix",
             "set_option maxRecDepth 8192",
             f"def labels : Nat := {packed(labels)}",
             f"theorem legal : Binary {N} labels := by decide +kernel",
             f"theorem size : {N} < R-1 := by decide +kernel"]
    statements, proofs, names = [], [], {}

    def theorem(name, statement, proof):
        statements.append(f"({statement})")
        proofs.append(name)
        lines.append(f"theorem {name} : {statement} := {proof}")

    for i, (key, data) in enumerate(sorted(scores.items())):
        # Keep arbitrary names out of generated Lean. Use a separate numerical index.
        names[key] = i
        validate(data.dtype == np.dtype("<f4") and data.shape == (N, 2), "wrong score type")
        neg, pos = data.view("<u4").T
        lines += [f"def o{i} : Output :=",
                  f"  ⟨{packed(neg)},", f"   {packed(pos)},", f"   {packed(data.argmax(1))}⟩"]
        theorem(f"verified{i}", f"o{i}.Exact {N}", "Output.accept (by decide +kernel)")
        cells = np.bincount(2*labels + data.argmax(1).astype("u1"), minlength=4)
        matrix = ", ".join(str(int(v)) for v in cells)
        theorem(f"counts{i}", f"matrix {N} labels o{i} = ⟨{matrix}⟩",
                f"certify_matrix size legal verified{i} (by decide +kernel)")

    for k, (left, right, result) in enumerate(pairs):
        a, b = names[left], names[right]
        c = ", ".join(str(int(result[f])) for f in ("before", "after", "changes", "lost", "gained"))
        theorem(f"comparison{k}", f"Checked {N} labels o{a} o{b} ⟨{c}⟩",
                f"certify size legal verified{a} verified{b} (by decide +kernel)")
        if result["equal"]:
            theorem(f"same{k}", f"o{a}.neg = o{b}.neg ∧ o{a}.pos = o{b}.pos", "by decide +kernel")

    lines.extend(["theorem checked : " + " ∧\n    ".join(statements) + " :=",
                  "  ⟨" + ", ".join(proofs) + "⟩", "#print axioms checked", "end SST2.Capture", ""])
    return "\n".join(lines)


def check_module(destination, module, root, payload, *, nanoda=False):
    from linear_replay import replay_module

    destination.mkdir(parents=True, exist_ok=True)
    proof = destination / f"{module}.lean"
    proof.write_bytes(payload)
    report = dict(root=root, proof_sha256=sha256(payload).hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["lake", "env", "lean", "-DwarningAsError=true", "-R", destination,
               "-o", Path(tmp) / f"{module}.olean", proof]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        (destination / "lean.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        validate(proc.returncode == 0 and not proc.stderr and
                 f"'{root}' depends on axioms:" in proc.stdout, (proc.stderr + proc.stdout)[:1500])
        if nanoda:
            report["independent"] = replay_module(module, root, Path(tmp))
    return report


def prove(destination, labels, scores, pairs, *, nanoda=False):
    payload = source(labels, scores, pairs).encode()
    checked = check_module(destination, "DistilCapture", "SST2.Capture.checked", payload, nanoda=nanoda)
    return dict(**checked, names=sorted(scores))
