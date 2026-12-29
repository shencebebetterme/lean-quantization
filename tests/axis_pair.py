"""Check the three typed captures together with leanchecker and Nanoda."""

import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from axis_record import load, require, validate
from qdq_axis import certificate, verdict
from replay import CONFIG, confirm, invoke

# Independent of the issuer's count and rejection proofs. Compare actual ORT
# outputs across files, then refute the result at a concrete, constant input.
CONTROLS = """
namespace Controls
abbrev good := First.AxisReplay.sample
abbrev fault := Omitted.AxisReplay.sample

theorem distinct : good ≠ Second.AxisReplay.sample := by
  intro h
  exact absurd (congrArg (fun t => t.plan.layout.shape) h) (by decide +kernel)

theorem heldFixed :
    good.plan.layout = fault.plan.layout ∧ good.plan.source = fault.plan.source ∧
    { good.plan.target with axis := none } = fault.plan.target ∧
    good.calibration.input = fault.calibration.input ∧ good.probe.input = fault.probe.input ∧
    good.calibration.source = fault.calibration.source ∧
    good.probe.source = fault.probe.source := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem optimized :
    good.calibration.target.enabled.map Prod.snd = fault.calibration.target.enabled.map Prod.snd ∧
    good.calibration.target.enabled.map Prod.fst ≠ fault.calibration.target.enabled.map Prod.fst ∧
    good.probe.target.enabled.map Prod.snd ≠ fault.probe.target.enabled.map Prod.snd := by
  decide +kernel

theorem refuted : ¬fault.Preserves := by
  intro h
  exact absurd (h.commute (fun _ => 2) 1 (by decide +kernel)) (by decide +kernel)

end Controls
"""


def source():
    header = "import Quantization.QAxis\n"
    parts = [header]
    roots = []
    for namespace, file in (("First", "nchw"), ("Second", "nhwc"), ("Omitted", "omitted")):
        raw, data = load(ROOT / "examples/axis" / f"{file}.json")
        validate(data)
        proof = certificate(raw, data, verdict(data)).decode()
        require(proof.startswith(header), "unexpected certificate import")
        parts.extend((f"namespace {namespace}", proof.removeprefix(header), f"end {namespace}"))
        claims = ("rejected", "legal", "different", "ownGraphs", "wrongAxis",
                  "sameCalibration", "separation") if namespace == "Omitted" else ("checked", "result")
        roots.extend(f"{namespace}.AxisReplay.{n}" for n in ("axes", "counts", *claims))
    roots.extend(f"Controls.{n}" for n in ("distinct", "heldFixed", "optimized", "refuted"))
    return "\n".join([*parts, CONTROLS]), roots


def main():
    text, roots = source()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "AxisEvidence.lean"
        path.write_text(text, encoding="utf-8")
        os.environ["LEAN_PATH"] = tmp
        invoke("lean", "--trust=0", "-s64000", "-DwarningAsError=true", f"--root={tmp}",
               "-o", path.with_suffix(".olean"), path)
        invoke("leanchecker", "AxisEvidence")
        config = Path(tmp) / "nanoda.json"
        config.write_text(json.dumps(CONFIG), encoding="utf-8")
        with tempfile.TemporaryFile() as stream:
            invoke("leanexport", "AxisEvidence", "--", *roots, stdout=stream)
            stream.seek(0)
            confirm(stream, roots)
            stream.seek(0)
            result = invoke("nanoda_bin", config, stdin=stream).decode()
        match = re.search(r"Checked ([0-9]+) declarations with no errors", result)
        require(match and int(match[1]) >= len(roots), "incomplete Nanoda replay")
        print(f"QDQ axis: {len(roots)} exported theorems. Nanoda: {match[0]}")


if __name__ == "__main__":
    main()
