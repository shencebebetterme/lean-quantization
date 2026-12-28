"""Bind the offline explorer to the checked-in report and sensitivity observations."""

import argparse
import base64
import hashlib
from html import escape
import json
from pathlib import Path
import re

from channels import recorded, tables


HERE = Path(__file__).resolve().parent
START = '<script type="application/json" id="measurements">\n'
END = '\n</script>'


def read_rows(source, name, width):
    block = source.split("def " + name + " : List ", 1)[1].split("]", 1)[0]
    rows = [list(map(int, record.split(", "))) for record in re.findall(r"⟨([0-9, -]+)⟩", block)]
    if not all(len(row) == width for row in rows):
        raise ValueError(f"wrong {name} width")
    return rows


def contents(run, previous):
    report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    if run and report != json.loads((run / "results.json").read_text(encoding="utf-8")):
        raise ValueError("exported graph report differs from results.json")
    source = (HERE / "Sensitivity.lean").read_text(encoding="utf-8")
    scales = read_rows(source, "scales", 2)
    events = read_rows(source, "rows", 7)
    if len(scales) != 32 or len(events) != 542:
        raise ValueError("missing certificate inputs")
    x, y, words = tables(recorded())[110]
    if scales != [[(word >> 64) % 2**31, word >> 95] for word in words]:
        raise ValueError("first convolution multiplier table mismatch")
    witness = report["crop_witness"]
    word = words[witness["nhwc"][-1]]
    if ([x, word % 2**32, y] != witness["scale_bits"]
            or (word >> 32) % 2**32 - 2**31 != witness["bias"]):
        raise ValueError("first observed channel does not match the scale and bias evidence")
    body = report["body"]
    if len(body["layout"]) != 64 or sum(h*w*c for _, h, w, c in body["layout"]) != body["activation_count"]:
        raise ValueError("incomplete layer layout")
    data = {"events": events, "scales": scales, "layout": body["layout"]}
    for field, filename, digest, size in [
        ("rgb", "crop.rgb", report["cases"]["crop"]["rgb_sha256"], 224*224*3),
        ("filters", "stem.bin", body["stem_sha256"], 32*(27+4)),
    ]:
        raw = ((run / filename).read_bytes() if run else
               base64.b64decode(previous[field], validate=True))
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{filename} digest mismatch")
        data[field] = base64.b64encode(raw).decode("ascii")
    data["cases"] = {}
    for name, case in report["cases"].items():
        outcomes = {}
        for mode, row in case.items():
            if mode in ("rgb_sha256", "input_sha256"):
                continue
            changes = row.get("changed_per_layer", [0] * 64)
            if len(changes) != 64 or sum(changes) != row["changed_activations"]:
                raise ValueError(f"{name}/{mode} incomplete trace")
            outcomes[mode] = {"changes": changes, "scores": [row["score_653"], row["score_668"]],
                              "winner": row["winner"], "bytes": row["changed_scores"]}
        data["cases"][name] = outcomes
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, help="read stem.bin and crop.rgb from a fresh export")
    parser.add_argument("--extract-crop", type=Path, metavar="DIR",
                        help="save the verified unsigned and signed input in a new directory")
    parser.add_argument("--write", action="store_true", help="rewrite only the inline evidence")
    args = parser.parse_args()
    page = HERE / "index.html"
    original = page.read_text(encoding="utf-8")
    license_text = escape((HERE / "LICENSE-CORAL.txt").read_text(encoding="utf-8"))
    prefix, license_block = original.split('<pre lang="en" id="coral">')
    _, suffix = license_block.split("</pre>", 1)
    full = prefix + '<pre lang="en" id="coral">' + license_text + "</pre>" + suffix
    before, payload = full.split(START)
    old, after = payload.split(END, 1)
    data = contents(args.from_run, json.loads(old))
    new = json.dumps(data, separators=(",", ":"))
    if "<" in new:
        raise ValueError("unexpected script delimiter")
    if args.write:
        page.write_text(before + START + new + END + after, encoding="utf-8")
    elif old != new or full != original:
        raise SystemExit("stale explorer data, run refresh.py --write")
    if args.extract_crop:
        pixels = base64.b64decode(data["rgb"], validate=True)
        signed = bytes(x ^ 128 for x in pixels)
        report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        if hashlib.sha256(signed).hexdigest() != report["cases"]["crop"]["input_sha256"]:
            raise ValueError("signed input digest mismatch")
        args.extract_crop.mkdir(parents=True)
        (args.extract_crop / "crop.rgb").write_bytes(pixels)
        (args.extract_crop / "crop.i8").write_bytes(signed)
    print("Checked RGB input, filters, Q31 parameters, 542 observations and both 64-layer traces.")


if __name__ == "__main__":
    main()
