"""Build the cross-project proof of the row-154 regression from the actual checkpoint."""
from pathlib import Path
import shutil
import tempfile

from demo import HERE, independent, require, run, setup_lean


def observed(path, metadata, pixels):
    """Use numeric literals only. No file-supplied names become Lean identifiers."""
    tensors = {t["name"]: t["data_offsets"] for t in metadata["tensors"]}
    require(tensors == {"bias": [0, 40], "weight": [40, 2600]}, "unexpected I32 parameter order")
    raw = path.read_bytes()
    header = int.from_bytes(raw[:8], "little")
    payload = raw[8 + header:]
    require(header == metadata["header_bytes"] and len(payload) == 2600, "wrong payload size")
    lines = ["import Classifier", "", "-- Derived from UCI Optdigits. See ../NOTICE.txt.",
             "namespace DigitAudit.Example", "",
             f"def pixels : Image := #v{list(map(int, pixels))}",
             f"def biases : ByteArray := ⟨#{list(payload[:40])}⟩", ""]
    names = []
    for j in range(10):
        name = f"weights{j}"
        names.append(name)
        base = 40 + 256 * j
        rows = [", ".join(map(str, payload[k:k+32])) for k in range(base, base+256, 32)]
        lines += [f"def {name} : ByteArray := ⟨#[", "  " + ",\n  ".join(rows) + "]⟩", ""]
    lines += ["def weights : Weights := (", "  #v[" + ", ".join(names) + "]",
              "    : Vector ByteArray 10).get", "", "end DigitAudit.Example", ""]
    return "\n".join(lines)


def prove(root, folder, arrays, metadata):
    source = observed(folder / "weights.safetensors", metadata, arrays["x"][154])
    require(int(arrays["labels"][154]) == 4, "wrong label")
    (folder / "Observed.lean").write_text(source, encoding="utf-8")
    for module in ("Classifier", "Regression"):
        shutil.copyfile(HERE / f"{module}.lean", folder / f"{module}.lean")
    # Keep generated source as evidence. Never reuse a compiled module from the case.
    modules = ["Checked", "Classifier", "Observed", "Regression"]
    roots = ["checked", "DigitAudit.aligned", "DigitAudit.addresses", "DigitAudit.metadata",
             "DigitAudit.deploy_from_file", "DigitAudit.Example.regression",
             "DigitAudit.Example.deployed_case"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        env, toolchain, _ = setup_lean(root, work, build=False)
        tools = ["elan", "run", toolchain]
        for module in modules:
            src = module + ".lean"
            shutil.copyfile(folder / src, work / src)
            output = run([*tools, "lean", "-DwarningAsError=true", "-o", module + ".olean", src],
                         work, env=env)
            require("sorryAx" not in output, "unresolved proof obligation")
            print(output, end="", flush=True)
        run([*tools, "leanchecker", *modules], work, env=env)
        independent(work, env, toolchain, modules, roots)
    return {"row": 154, "input_codes": arrays["codes"][154].tolist(),
            "source": int(arrays["onnx"][154]), "direct": int(arrays["direct"][154]),
            "corrected": int(arrays["corrected"][154]), "roots": roots}
