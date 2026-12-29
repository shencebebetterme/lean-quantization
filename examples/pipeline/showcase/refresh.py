#!/usr/bin/env python3
"""Update the self-contained lab from the actual binaries and a verified trace."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from demo import QUANT, replay, require, run
sys.path.insert(0, str(QUANT / "examples/digits"))
from records import labeled_codes


def cli(folder, binary, *args, status=0):
    return json.loads(run([folder / ".lake/build/bin" / binary, *args], folder, status))


def qwen_report(result):
    require(result["ok"] and result["source"] == "index_capture", "need a verified index capture")
    shards = []
    layers = (0, 10, 15, 23)
    require(result["shard_count"] == len(layers), "unexpected shard count")
    for row, layer in zip(result["shards"], layers):
        name = f"model.layers.{layer}.input_layernorm.weight"
        t = next(t for t in result["tensors"] if t["name"] == name)
        require(t["shard"] == row["shard"] and t["shape"] == [3584] and t["dtype"] == "BF16",
                "unexpected model layout")
        lo, hi = t["file_offsets"]
        require(t["http_range"] == f"bytes={lo}-{hi-1}" and hi - lo == t["byte_count"] == 7168,
                "incorrect tensor extent")
        shards.append([row["file_bytes"], row["requested_bytes"], row["tensor_count"], layer, lo])
    require(sum(s[1] for s in shards) == 38864 and result["index_bytes"] == 27752 and
            sum(s[0] for s in shards) == 15231271888 and sum(s[2] for s in shards) == 339,
            "unexpected checkpoint statistics")
    matrix = next(t for t in result["tensors"] if t["name"] == "model.embed_tokens.weight")
    lo, hi = matrix["file_offsets"]
    rows, width = matrix["shape"]
    require(matrix["shard"] == result["shards"][0]["shard"] and matrix["dtype"] == "BF16" and
            [lo, rows, width] == [9376, 152064, 3584] and
            hi - lo == matrix["byte_count"] == rows * width * 2 and hi == shards[0][-1],
            "unexpected embedding matrix")
    return {"shards": shards, "indexBytes": result["index_bytes"], "embedding": [lo, rows, width]}


def read_profile(shift, iz, oz):
    args = ["1073741824", str(shift), str(iz), str(oz)]
    scan = cli(QUANT, "qaudit", "scan", *args)
    flags = cli(QUANT, "qaudit", "check-rvv", *args, status=1)
    rows = run([QUANT / ".lake/build/bin/qaudit", "rows", *args], QUANT)
    values = [[int(r[k]) for k in ("x", "onnx", "tosa", "corrected")]
              for r in csv.DictReader(io.StringIO(rows))]
    require([v[0] for v in values] == list(range(-128, 128)), "incomplete byte domain")
    require(all(v[1] == v[3] for v in values), "unsound correction")
    require([v[0] for v in values if v[1] != v[2]] == scan["mismatch_inputs"], "bad scan")
    return {"args": args, "rows": values, "hidden": scan["hidden_by_saturation"],
            "different": scan["mismatches"], "events": flags["mismatch_inputs"]}


def digit_report(old, case):
    """Replay the entire checked-in cohort with the compiled gate, keeping only changes."""
    rows = labeled_codes()
    require(len(rows) == 1797 and all(len(row) == 10 for row, _ in rows), "invalid cohort")
    inputs = "".join(json.dumps(row) + "\n" for row, _ in rows)
    result = subprocess.run([QUANT / ".lake/build/bin/qaudit", "argmax", "1073741824", "31", "0", "0"],
                            input=inputs, text=True, capture_output=True, timeout=60)
    require(result.returncode == 1, "expected decision changes")
    decisions = [json.loads(line) for line in result.stdout.splitlines()]
    features = {}
    if case:
        import numpy as np
        with np.load(case / "io.npz", allow_pickle=False) as archive:
            require(archive["codes"].tolist() == [row for row, _ in rows] and
                    archive["labels"].tolist() == [label for _, label in rows],
                    "unexpected cohort values")
            for key, field in (("onnx", "onnx"), ("direct", "tosa"), ("corrected", "corrected")):
                require(archive[key].tolist() == [d[field] for d in decisions],
                        "cohort differs from graph outputs")
            for i, cells in enumerate(archive["x"].tolist()):
                features[i] = "".join("0123456789abcdefg"[x] for x in cells)
    else:
        features = {row[0]: row[-1] for row in old["cases"]}
    changed, bins = [], [0, 0, 0]
    a = b = robust = 0
    for i, ((codes, label), row) in enumerate(zip(rows, decisions, strict=True)):
        ref, direct = row["onnx"], row["tosa"]
        require(row["row"] == i and ref == row["corrected"], "unexpected repaired decision")
        a += ref == label
        b += direct == label
        robust += row["robust"]
        if ref == direct:
            continue
        category = 0 if ref == label else 1 if direct == label else 2
        bins[category] += 1
        glyph = features[i]
        require(re.fullmatch("[0-9a-g]{64}", glyph) is not None, "invalid 8 × 8 input")
        changed.append([i, label, ref, direct, category, codes, glyph])
    require([a, b, robust] == [1589, 1601, 1587] and bins == [12, 24, 4], "bad digit results")
    return {"rows": len(rows), "ref": a, "direct": b, "robust": robust, "cases": changed}


def snapshot(root, case, qwen):
    safe, arrow, stable = (root / ("lean-" + n) for n in ("safetensors", "apache-arrow", "stablehlo"))
    profiles = [read_profile(*p) for p in ((31, 0, 0), (31, 0, 127), (38, -1, 127))]
    require([p["different"] for p in profiles] == [64, 32, 0], "unexpected profiles")
    require(profiles[2]["events"] == [127], "unexpected vxsat witness")
    file = case / "codes.safetensors"
    raw = file.read_bytes()
    view = cli(safe, "safetensors-check", "--json", "--tensor", "codes", file)
    shift = view["requested_bytes"]
    plan = cli(arrow, "arrow-slice", case / "slice.json")
    layout = cli(stable, "shlo-check", "--limit", "0", case / "layout.json")
    require(layout["output_shape"] == [16, 16] and layout["status"] == "equivalent", "layout error")
    with (case / "trace.csv").open(newline="") as data:
        reader = csv.reader(data)
        next(reader)
        trace = [list(map(int, row)) for row in reader]
    require([r[1:] for r in trace] == profiles[0]["rows"], "trace vs quantizer disagreement")
    for i, (address, x, *_) in enumerate(trace):
        require(address == plan["offset"] + i and plan["values"][i] == x and
                raw[shift + address] == x % 256, "wrong backing byte")
    require((shift, plan["offset"]) == (128, 6), "unexpected offsets")
    pairs = run(["lake", "env", "lean", "--run", "examples/argmax/Rows.lean"], QUANT)
    changed = [list(map(int, row)) for row in csv.reader(io.StringIO(pairs))]
    require(len(changed) == 191 and all(row[2] == row[4] for row in changed), "unexpected ArgMax")
    large = cli(stable, "shlo-check", "--limit", "0", "examples/qkt.json")
    bad = cli(stable, "shlo-check", "--limit", "0", "examples/qkt-wrong.json", status=1)
    require(large["status"] == "same_inputs" and bad["status"] == "operand_mismatch", "Q K^T")
    require(bad["witness"]["canonical"] == [0, 0, 1, 0], "unexpected operand witness")
    req = json.loads((stable / "examples/qkt-wrong.json").read_text())
    req["after"]["rhs"]["contracting_dimensions"] = [3]
    src = json.loads((arrow / "examples/wrong-mask.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.json"
        path.write_text(json.dumps(req))
        good = cli(stable, "shlo-check", "--limit", "0", path)
        require(good["status"] == "same_inputs", "expected valid contraction")
        wrong = cli(arrow, "arrow-slice", "--trace", "examples/wrong-mask.json", status=1)
        src["candidate"]["column"]["validity"] = "05"
        fixed = arrow / "examples/matching-mask.json"
        require(src == json.loads(fixed.read_text()), "expected to change only bit 1")
        require(cli(arrow, "arrow-slice", "--trace", fixed)["matches"], "corrected Arrow mask")
        del src["candidate"]
        column = cli(arrow, "arrow-slice", "--trace", "examples/binary.json")
        src["column"]["data"] = "78794100ff4243"
        path.write_text(json.dumps(src))
        require(cli(arrow, "arrow-slice", "--trace", path) == column, "visible null bytes")
    return {"profiles": profiles, "offsets": [shift, plan["offset"]], "changed": changed,
            "dot": {"total": large["ordered_pairs"], "bad": bad["witness"]},
            "model": qwen, "arrow": column, "row": wrong["error"]["row"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=QUANT.parent)
    parser.add_argument("--case", type=Path, help="a fresh output of examples/pipeline/demo.py")
    parser.add_argument("--hub-report", type=Path, help="output of examples/hub.py qwen7b --list")
    parser.add_argument("--digits-case", type=Path, help="check the glyphs against examples/digits/run.py output")
    parser.add_argument("--check", action="store_true", help="fail on stale results, without writing")
    args = parser.parse_args()
    page = HERE / "index.html"
    source = page.read_text()
    begin = '<script type="application/json" id="evidence">\n'
    prefix, rest = source.split(begin)
    old, suffix = rest.split("\n</script>", 1)
    qwen = (qwen_report(json.loads(args.hub_report.read_text())) if args.hub_report
            else json.loads(old)["model"])
    root = args.workspace.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        case = args.case.resolve() if args.case else Path(tmp)
        if not args.case:
            replay(root, case, build=True)
        data = snapshot(root, case, qwen)
        data["digits"] = digit_report(json.loads(old).get("digits"), args.digits_case)
    encoded = json.dumps(data, separators=(",", ":"), sort_keys=True).replace("<", "\\u003c")
    if args.check:
        require(encoded == old, "stale evidence in the offline lab")
    else:
        page.write_text(prefix + begin + encoded + "\n</script>" + suffix)
    print("Offline lab matches the four CLIs, all ArgMax pairs and the 1,797-row labeled cohort")


if __name__ == "__main__":
    main()
