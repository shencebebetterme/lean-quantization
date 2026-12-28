"""Embed the verified intervention archive in a standalone local HTML file."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

from arc_replay import ARCHIVE, HERE
from switch_records import SAMPLES, replay

PAGE = HERE / "index.html"
START = '<script type="application/json" id="measurements">'
END = '</script>'


def bundle(folder):
    replay(folder)
    record = json.loads((folder / "q3switch.json").read_text())
    dots = json.loads((folder / "q3dots.json").read_text())
    scores = (ARCHIVE / "q3.bin").read_bytes()
    bits = (folder / "q3switch.bin").read_bytes()
    cases = []
    for sample, label in zip(SAMPLES, ("Mercury_400752", "Mercury_7233345"), strict=True):
        row = scores[44*sample:44*(sample+1)]
        runs = []
        for direct, mode in enumerate(("dnnl-folded", "dnnl-direct")):
            s = record["sweeps"][f"{sample}-{direct}"]
            source = dots["runs"][mode][str(sample)]
            first = s["witness"]
            selected = None if not first else {k: first[k] for k in ("index", "a", "b", "start", "z")}
            base = row[4+20*direct:20+20*direct]
            runs.append(dict(candidate=s["stats"]["cells"], flips=s["stats"]["changed"], base=base.hex(),
                             first=selected, total=source["cells"], answer=s["answer"], token=source["unrestricted"]))
        cases.append(dict(sample=sample, label=label, gold=row[1], runs=runs))
    return dict(cases=cases, sha256=record["records_sha256"], data=b64encode(bits).decode("ascii"))


def rendered(page, folder):
    head, rest = page.split(START)
    _, tail = rest.split(END, 1)
    body = json.dumps(bundle(folder), sort_keys=True, separators=(",", ":"), allow_nan=False)
    if "<" in body:
        raise ValueError("unexpected HTML delimiter")
    return head + START + body + END + tail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "evidence")
    parser.add_argument("--refresh", action="store_true", help="replace the embedded data")
    args = parser.parse_args()
    page = PAGE.read_text()
    updated = rendered(page, args.directory)
    if args.refresh:
        PAGE.write_text(updated)
    elif updated != page:
        raise SystemExit("stale embedded data")
