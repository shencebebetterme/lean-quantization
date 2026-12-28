"""Generate a closed Lean theorem about one observed 384-column query row."""

import argparse
from hashlib import sha256
import json
from operator import index
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np

from reference import oracle, projections

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def packed(x):
    if x.nbytes != 384:
        raise ValueError("expected 384 bytes per row or column")
    return f"0x{int.from_bytes(x.tobytes(), 'little'):0768x}"


def record(values):
    return "⟨" + ", ".join(str(index(v)) for v in values) + "⟩"


def live(trace):
    def numbers(key):
        return list(map(index, trace[key]))

    mid = numbers("words") + [index(trace["widened"])] if "words" in trace else []
    return (f"⟨{numbers('code')}, {numbers('a_u8')}, {numbers('b_s8')}, "
            f"{index(trace['before'])}, {mid}, {index(trace['after'])}⟩")


def source(case, avx, vnni):
    """Only integer literals from the captures enter the generated program."""
    if case.expected is None:
        raise ValueError("--lean requires the recorded ORT expected array")
    x, avx_step = avx
    y, vnni_step = vnni
    if x.shape != (5, 384) or y.shape != x.shape or case.b.shape != (384, 384):
        raise ValueError("expected five observed output rows with 384 columns")
    lines = [(HERE / "Replay.lean").read_text(), "namespace OneDNN.Capture",
             "set_option maxRecDepth 8192", "set_option maxHeartbeats 8000000", "",
             f"def row : Nat := {packed(case.a[0])}", f"def z : Int := {index(case.z)}", ""]
    proofs, weights, observations = [], [], []
    for i in range(0, 384, 4):
        w, o = f"w{i}", f"o{i}"
        weights.append(w)
        observations.append(o)
        group = range(i, i + 4)
        cols = ",\n  ".join(packed(case.b[:, j]) for j in group)
        obs = ",\n  ".join(f"⟨{index(case.expected[0,j])}, {record(x[:,j])}, {record(y[:,j])}⟩"
                           for j in group)
        lines += [f"def {w} : List Nat := [\n  {cols}]",
                  f"def {o} : List Observation := [\n  {obs}]", ""]
        proofs.append(f"theorem check{i} : {w}.map (replay z row) = {o} := by decide +kernel")
    names = ", ".join(f"check{i}" for i in range(0, 384, 4))
    lines += proofs + [
        "def weights := " + " ++ ".join(weights),
        "def observations := " + " ++ ".join(observations),
        "theorem shape : weights.length = 384 ∧ observations.length = 384 ∧",
        "    row < 256^384 ∧ weights.all (· < 256^384) = true := by decide +kernel",
        "theorem results : weights.map (replay z row) = observations := by",
        f"  simp only [weights, observations, List.map_append, {names}]",
        "theorem fixed {o : Observation} (h : o ∈ observations) : Restored o := by",
        "  rw [← results] at h",
        "  obtain ⟨w, _, rfl⟩ := List.mem_map.mp h",
        "  exact restored z row w",
        "theorem split_path :",
        "    observations.map (fun o => o.avx2.split) = weights.map (splitDot z 192 row) ∧",
        "    observations.map (fun o => o.vnni.split) = weights.map (splitDot z 192 row) := by",
        "  rw [← results, List.map_map, List.map_map]",
        "  constructor <;> apply List.map_congr_left <;> intro w _ <;> exact (splitDot_eq ..).symm",
        "theorem changed : observations.countP (fun o => o.avx2.direct != o.ort) = 20 :=",
        "  by decide +kernel",
        f"def captured : Live × Live := ({live(avx_step)}, {live(vnni_step)})",
        "theorem lane : live row weights[17]! = captured := by decide +kernel",
        "theorem propagated :",
        "    let o := observations[17]!",
        "    o.avx2.direct - o.ort = captured.1.after - captured.2.after ∧",
        "    o.avx2.direct - o.ort = 3153 ∧ o.ort = -16966 := by decide +kernel",
        "end OneDNN.Capture", "",
    ]
    return "\n".join(lines)


def prove(case, avx, vnni, artifacts, *, expected_digest=None):
    roots = [f"OneDNN.Capture.{name}" for name in
             ("shape", "results", "fixed", "split_path", "changed", "lane", "propagated")]
    result = kernel_check(source(case, avx, vnni), roots, artifacts,
                          "all 384 captured CLS query outputs", expected_digest=expected_digest)
    result["changed_columns"] = [i for i, v in enumerate(avx[0][0]) if v != case.expected[0, i]]
    return result


def kernel_check(program, roots, artifacts, title, *, expected_digest=None):
    digest = sha256(program.encode()).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("reconstructed Lean source differs from the recorded CPU run")
    sys.path.insert(0, str(ROOT / "scripts"))
    from replay import CONFIG, confirm

    if artifacts:
        (artifacts / "Capture.lean").write_text(program)
    subprocess.run(["lake", "--wfail", "build", "Quantization.Pair.Scalar"], cwd=ROOT, check=True)
    with TemporaryDirectory(prefix="lf-capture-") as tmp:
        work = Path(tmp)
        (work / "Capture.lean").write_text(program)
        (work / "nanoda.json").write_text(json.dumps(CONFIG))
        tools = ["elan", "run", (ROOT / "lean-toolchain").read_text().strip()]
        env = dict(os.environ, LEAN_PATH=os.pathsep.join([tmp, str(ROOT / ".lake/build/lib/lean")]))
        env.setdefault("LEAN_NUM_THREADS", "4")

        def run(*args, **kwargs):
            return subprocess.run([*tools, *args], cwd=work, env=env, check=True, **kwargs)

        print(f"Checking {title} in Lean", flush=True)
        run("lean", "-DwarningAsError=true", "-o", "Capture.olean", "Capture.lean")
        print("Replaying the exported proof terms with Nanoda", flush=True)
        with TemporaryFile() as stream:
            proc = run("leanexport", "Capture", "--", *roots, stdout=stream, stderr=subprocess.PIPE)
            if proc.stderr.strip():
                raise RuntimeError(proc.stderr.decode(errors="replace")[:1000])
            stream.seek(0)
            confirm(stream, roots)
            stream.seek(0)
            check = run("nanoda_bin", "nanoda.json", stdin=stream,
                        capture_output=True, text=True)
            status = re.search(r"Checked ([0-9]+) declarations with no errors", check.stdout)
            if check.stderr.strip() or not status or int(status[1]) < len(roots):
                raise RuntimeError((check.stderr or check.stdout)[-1000:])
    return dict(roots=roots, source_sha256=digest, nanoda=status[0])


def reconstruct(case, report):
    """Recreate the data section of the published proof without running oneDNN.

    This is useful on a non-VNNI host. All ten rows are determined by the
    integer oracle. The caller must check the *whole program* against the hash
    recorded when the observations came directly from the oneDNN runner.
    """
    q = report["projections"][0]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.bin"
        case.write(path)
        if sha256(path.read_bytes()).hexdigest() != q["input_sha256"]:
            raise ValueError("input differs from the recorded MiniLM Q projection")
    ref = oracle(case)
    if sha256(ref.exact.astype("<i4")).hexdigest() != q["exact_sha256"]:
        raise ValueError("i64 reference differs from the recorded MiniLM Q projection")
    compensation = case.z * case.b.sum(axis=0)

    def restored(mode, direct):
        rows = np.stack([direct, direct + compensation, ref.primary[0], ref.exact[0], ref.exact[0]])
        return rows, report["backends"][mode]["live_lane"]

    return restored("avx2", ref.paired[0]), restored("native", ref.exact[0])


def main():
    parser = argparse.ArgumentParser(description="Replay the saved certificate without oneDNN or GDB")
    parser.add_argument("--input", type=Path, required=True, help="MiniLM sample.npz from capture")
    parser.add_argument("--artifacts", type=Path, help="save Capture.lean in a new directory")
    args = parser.parse_args()
    if args.artifacts:
        args.artifacts.mkdir(parents=True, exist_ok=False)
    report = json.loads((HERE / "evidence/minilm.json").read_text())
    case, = projections(None, args.input)
    avx, vnni = reconstruct(case, report)
    print("Reconstructing the saved CPU certificate from the sample and register trace", flush=True)
    result = prove(case, avx, vnni, args.artifacts, expected_digest=report["proof"]["source_sha256"])
    if result != report["proof"]:
        raise ValueError(f"replay summary differs from the recorded proof: {result}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
