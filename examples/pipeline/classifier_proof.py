"""Certify the whole labeled test set and the row-154 regression from the checkpoint."""
from pathlib import Path
import shutil
import tempfile

from demo import HERE, independent, require, run, setup_lean
from batch_inputs import batch_source
from prediction_inputs import arrow_source, decisions_source
from check_alignment import check_alignment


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
    inputs = batch_source(folder / "weights.safetensors", arrays["x"], arrays["labels"])
    (folder / "BatchInputs.lean").write_text(inputs, encoding="utf-8")
    predictions = decisions_source(arrays["onnx"], arrays["direct"])
    (folder / "Predictions.lean").write_text(predictions, encoding="utf-8")
    (folder / "PredictionViews.lean").write_text(arrow_source(folder), encoding="utf-8")
    cohort = HERE.parent / "digits/Cohort.lean"
    require((folder.parent / "Cohort.lean").read_bytes() == cohort.read_bytes(),
            "expected the original labeled score certificate")
    for module in ("Classifier", "Regression", "Batch", "BatchBounds", "AllRows", "PredictionAudit"):
        shutil.copyfile(HERE / f"{module}.lean", folder / f"{module}.lean")
    # Keep generated source as evidence. Never reuse a compiled module from the case.
    modules = ["Checked", "Classifier", "Observed", "Regression", "Cohort",
               "Batch", "BatchBounds", "BatchInputs", "AllRows",
               "Predictions", "PredictionViews", "PredictionAudit"]
    roots = ["checked", "DigitAudit.aligned", "DigitAudit.addresses", "DigitAudit.metadata",
             "DigitAudit.deploy_from_file", "DigitAudit.Example.regression",
             "DigitAudit.Example.deployed_case", "Optdigits.checked"]
    roots += [f"DigitAudit.Batch.{name}" for name in (
        "dotFast_correct", "run_eq", "coefficients_ok", "valid_inputs", "verified",
        "file_scores", "count", "original_scores", "measured", "before_rewrite",
        "accumulators", "scores_fit", "restored", "winners", "row154")]
    roots += [f"DigitAudit.Output.{name}" for name in (
        "predictions", "reference_column", "direct_column", "corrected_matches",
        "corrected_column", "differences", "changed_count")]
    roots += [f"DigitAudit.{side}.{name}" for side in ("Direct", "Corrected")
              for name in ("slice", "statistics", "checked", "positions", "decision")]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        env, toolchain, _ = setup_lean(root, work, build=False)
        tools = ["elan", "run", toolchain]
        for module in modules:
            src = module + ".lean"
            shutil.copyfile(cohort if module == "Cohort" else folder / src, work / src)
            print(f"Checking {src} in Lean", flush=True)
            output = run([*tools, "lean", "-DwarningAsError=true", "-o", module + ".olean", src],
                         work, env=env)
            require("sorryAx" not in output, "unresolved proof obligation")
            print(output, end="", flush=True)
        print("Replaying the batch and row certificates in leanchecker", flush=True)
        run([*tools, "leanchecker", *modules], work, env=env)
        print(f"Exporting {len(roots)} theorem roots for Nanoda", flush=True)
        independent(work, env, toolchain, modules, roots)
        require(all(arrays["labels"][i] == 9 and arrays["robust"][i] for i in (69, 275)),
                "unexpected labels for the alignment test")
        check_alignment(root, folder, work, env, toolchain)
    return {"row": 154, "input_codes": arrays["codes"][154].tolist(),
            "source": int(arrays["onnx"][154]), "direct": int(arrays["direct"][154]),
            "corrected": int(arrays["corrected"][154]), "roots": roots,
            "alignment_test": {"swapped": [69, 275], "diffs_unchanged": True,
                               "model_bindings_rejected": 2},
            "batch": {"rows": len(arrays["x"]), "features": int(arrays["x"].size),
                      "scores": int(arrays["codes"].size), "parameter_bytes": 2600}}
