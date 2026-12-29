#!/usr/bin/env python3
"""Recheck the UCI classifier across the Safetensors, StableHLO and Arrow projects."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from demo import QUANT, arrow_certificate, require
from classifier_proof import prove
sys.path.insert(0, str(QUANT / "examples/digits"))
from records import check_arrays, labeled_codes


def checkpoint(root, folder, arrays):
    from safetensors.numpy import load_file, save_file
    path = folder / "weights.safetensors"
    save_file({key: arrays[key] for key in ("weight", "bias")}, path)
    tensors = load_file(path)
    cli = root / "lean-safetensors/.lake/build/bin/safetensors-check"
    report = json.loads(subprocess.check_output([cli, "--json", "--list", path]))
    require(report["ok"] and report["tensor_count"] == len(tensors) == 2 and
            sorted(t["name"] for t in report["tensors"]) == sorted(tensors) == ["bias", "weight"] and
            report["data_bytes"] == 2600, "unexpected checkpoint metadata")
    contents = path.read_bytes()
    for tensor in report["tensors"]:
        key = tensor["name"]
        begin, end = tensor["file_offsets"]
        require(tensor["dtype"] == "I32" and tensor["shape"] == list(arrays[key].shape),
                "unexpected tensor layout")
        actual = np.frombuffer(contents[begin:end], dtype="<i4").reshape(tensor["shape"])
        np.testing.assert_array_equal(actual, tensors[key], strict=True)
        np.testing.assert_array_equal(actual, arrays[key], strict=True)
    # Independently recover the two competing scores for test row 154
    # using only the selected rows of the weight and bias tensors.
    report["selected_rows"] = {}
    for k in (1, 4):
        fields = {}
        for key, width in (("bias", 4), ("weight", 256)):
            result = json.loads(subprocess.check_output(
                [cli, "--json", "--tensor", key, "--rows", str(k), "1", path]))
            selection = result["tensors"][0]["rows"]
            start, stop = selection["file_offsets"]
            require(stop - start == width and selection["http_range"] == f"bytes={start}-{stop-1}"
                    and selection["leading_bits"] == selection["trailing_bits"] == 0,
                    f"wrong row slice for {key}[{k}]")
            report["selected_rows"][f"{key}[{k}]"] = selection
            with path.open("rb") as fp:
                fp.seek(start)
                fields[key] = np.frombuffer(fp.read(width), dtype="<i4")
            np.testing.assert_array_equal(fields[key], np.atleast_1d(tensors[key][k]), strict=True)
        score = arrays["x"][154].astype(np.int64) @ fields["weight"] + fields["bias"][0]
        require(score == arrays["scores"][154, k], f"selected class {k} score differs")
    report["path"] = path.name
    return report, tensors


def fold(root, folder, arrays, tensors):
    import jax
    from jax import lax
    sys.path.insert(0, str(root / "lean-stablehlo/tools"))
    from export_examples import lower_dot
    from fold_transpose import checked_candidate
    from replay_qkt import interpret

    def linear(x, w):
        return lax.dot_general(x, lax.transpose(w, (1, 0)), (((1,), (0,)), ((), ())))

    x, weight = arrays["x"], tensors["weight"]
    before = lower_dot(linear, x.shape, weight.shape, dtype=np.int32)
    rc, report, after, proof = checked_candidate(before, "rhs", 0)
    require(rc == 0 and report["kernel_replay"] and report["ordered_pairs"] == 1150080,
            f"rewrite rejected {report}")
    expected = x @ weight.T
    scores = expected + tensors["bias"]
    np.testing.assert_array_equal(scores, arrays["scores"], strict=True)
    np.testing.assert_array_equal(np.asarray(jax.jit(linear)(x, weight)), expected, strict=True)
    for path, text in (("before.mlir", before), ("after.mlir", after)):
        np.testing.assert_array_equal(interpret(text, x, weight), expected, strict=True)
        (folder / path).write_text(text)
    (folder / "Checked.lean").write_text(proof)
    codes = np.clip(np.rint(scores / int(arrays["scale"])), -128, 127).astype(np.int8)
    np.testing.assert_array_equal(codes, arrays["codes"], strict=True)
    return report


SQL = """SELECT count(*) AS rows,
                count(*) FILTER (WHERE onnx = label) AS reference_correct,
                count(*) FILTER (WHERE direct = label) AS direct_correct,
                count(*) FILTER (WHERE corrected = label) AS corrected_correct,
                count(*) FILTER (WHERE direct != onnx) AS changes,
                count(*) FILTER (WHERE direct = label AND onnx != label) AS improvements,
                count(*) FILTER (WHERE onnx = label AND direct != label) AS regressions,
                count(*) FILTER (WHERE onnx != direct AND onnx != label AND direct != label)
                  AS wrong_switches,
                count(*) FILTER (WHERE onnx != corrected) AS corrected_changed_decisions,
                count(*) FILTER (WHERE robust) AS robust,
                count(*) FILTER (WHERE robust AND onnx != direct) AS robust_changes
         FROM read_parquet(?)"""


def predictions(root, folder, arrays, summary):
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq
    sys.path.insert(0, str(root / "lean-apache-arrow/scripts"))
    from audit import check_candidate

    n = len(arrays["onnx"])
    table = pa.table({
        "row_id": pa.array(np.arange(n, dtype=np.int32)),
        "label": pa.array(arrays["labels"], type=pa.int8()),
        **{key: pa.array(arrays[key], type=pa.int8()) for key in ("onnx", "direct", "corrected")},
        "robust": pa.array(arrays["robust"]),
    })
    path = folder / "predictions.parquet"
    pq.write_table(table, path, row_group_size=256, compression="zstd")
    groups = pq.ParquetFile(path)
    read = pa.Table.from_batches(list(groups.iter_batches(batch_size=256)))
    require(read.equals(table), "Parquet round trip changed values")
    # Independent, padded reference. The slice starts inside physical chunk 0
    # and spans many boundaries that differ from the Parquet reader's.
    values = np.pad(arrays["onnx"].astype(np.int8), (7, 2), constant_values=-1)
    chunks = pa.chunked_array([pa.array(values[i:i+127]) for i in range(0, len(values), 127)])
    require(chunks.num_chunks != read["direct"].num_chunks, "expected different chunk layouts")
    comparisons = {key: check_candidate(chunks, [(7, n)], read[key], trace=True, diff_limit=64,
                                        save=folder / f"{key}.json")
                   for key in ("direct", "corrected")}
    error = comparisons["direct"]["lean"]["error"]
    indices = np.flatnonzero(arrays["onnx"] != arrays["direct"])
    for key, expected in (("direct", indices.tolist()), ("corrected", [])):
        diff = comparisons[key]["lean"]["diff"]
        require(diff == dict(expected_length=n, actual_length=n, rows=expected,
                             mismatch_count=len(expected)), f"wrong {key} difference list")
        comparisons[key]["certificate"] = arrow_certificate(root, folder / f"{key}.json", diff)
    require(error["row"] == int(indices[0]) == 5 and error["expected"]["value"] == 3 and
            error["actual"]["value"] == 9 and comparisons["corrected"]["ok"],
            "unexpected first decision mismatch")
    with duckdb.connect(config={"threads": 2}) as db:
        data = db.execute(SQL, [str(path)])
        totals = dict(zip([c[0] for c in data.description], data.fetchone(), strict=True))
        require(totals.pop("robust_changes") == 0, "changed prediction on a robust row")
        require(totals == {key: summary[key] for key in totals}, f"SQL totals differ {totals}")
    (folder / "audit.sql").write_text(SQL.replace("?", "'predictions.parquet'") + ";\n")
    return {"source_chunks": chunks.num_chunks, "candidate_chunks": read["direct"].num_chunks,
            "comparisons": comparisons, "duckdb": duckdb.__version__, "sql_counts": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="newly generated examples/digits/run.py output")
    parser.add_argument("--workspace", type=Path, default=QUANT.parent)
    args = parser.parse_args()
    root = args.workspace.resolve()
    case = args.case.resolve()
    summary = json.loads((case / "report.json").read_text())
    with np.load(case / "io.npz", allow_pickle=False) as src:
        arrays = dict(src)
    require(summary["rows"] == 1797 and summary["first_scale"] == int(arrays["scale"]) == 16384
            and summary["second_scale"] == 32768, "unexpected classifier calibration")
    check_arrays(arrays, labeled_codes())
    folder = case / "pipeline"
    folder.mkdir()
    metadata, tensors = checkpoint(root, folder, arrays)
    report = {"safetensors": metadata, "stablehlo": fold(root, folder, arrays, tensors),
              "arrow": predictions(root, folder, arrays, summary)}
    report["proof"] = prove(root, folder, arrays, metadata)
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("650 signed weights and biases matched the Safetensors file ranges")
    print("Lean checked all 1,797 rows from features and parameter bytes, including i32 bounds")
    print("1,150,080 ordered products preserved, all 17,970 scores agree with ONNX")
    print("All 40 changed row indices match. Corrected Parquet column matched all 1,797 rows")
    print(json.dumps(report["arrow"]["sql_counts"]))


if __name__ == "__main__":
    main()
