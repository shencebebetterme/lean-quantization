#!/usr/bin/env python3
"""Update the self-contained lab from the actual binaries and a verified trace."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from demo import QUANT, replay, require, run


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
    return {"shards": shards, "indexBytes": result["index_bytes"]}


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


def snapshot(root, case, qwen):
    safe, arrow, stable = (root / ("lean-" + n) for n in ("safetensors", "arrow", "stablehlo"))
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
    encoded = json.dumps(data, separators=(",", ":"), sort_keys=True).replace("<", "\\u003c")
    if args.check:
        require(encoded == old, "stale evidence in the offline lab")
    else:
        page.write_text(prefix + begin + encoded + "\n</script>" + suffix)
    print("Offline lab matches the four CLIs and the complete ArgMax witness list")


if __name__ == "__main__":
    main()
