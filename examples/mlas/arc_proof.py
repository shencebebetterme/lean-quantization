"""Check the compact ARC score captures without model weights, ORT or QEMU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXCHANGES = {"qwen25": 4, "qwen3": 8}
GAINS = {"qwen25": 4, "qwen3": 10}
PAIRS = {"disabled": ("stock", "perm"),
         "optimized": ("optimized-stock", "optimized-perm"),
         "cross": ("perm", "native-perm")}
LOCAL = {"adjacent": ("stock", "adjacent"), "context": ("except", "both")}
STRIDE = 44


def unpack(family, data):
    groups = {}
    sizes = {**dict.fromkeys(PAIRS, 32), "exchange": EXCHANGES[family], "gain": GAINS[family]}
    if family == "qwen25":
        sizes.update(dict.fromkeys(LOCAL, 32))
    for key, count in sizes.items():
        chunk, data = data[:count*STRIDE], data[count*STRIDE:]
        if len(chunk) != count*STRIDE:
            raise ValueError(f"truncated {family} score records")
        groups[key] = [chunk[i:i+STRIDE] for i in range(0, len(chunk), STRIDE)]
    if data:
        raise ValueError("trailing score bytes")
    return groups


def load(family):
    pins = json.loads((HERE / "arc.json").read_text())
    data = (HERE / f"arc-{family}.bin").read_bytes()
    if sha256(data).hexdigest() != pins["answers"][family]:
        raise ValueError(f"wrong {family} score records")
    return unpack(family, data)


def pack(question, left, right):
    """Copy the words that Choices.lean checked against the full vocabulary."""
    n = question["choices"]
    words = []
    for row in (left, right):
        if len(row["bits"]) != n:
            raise ValueError("wrong number of answer words")
        words.extend(row["bits"] + [0xff7fffff] * (5-n))
    return struct.pack("<4B10I", n-1, question["gold"], left["prediction"], right["prediction"], *words)


def exchanges(question, diagnostic):
    variants = diagnostic["exchange"]["records"]
    clean = variants["keep-none"]["rows"][0]
    keys = sorted(variants, key=lambda k: (k.count("-") if k != "keep-none" else 0, k))
    return [pack(question, variants[key]["rows"][0], clean) for key in keys]


def gains(question, found):
    before, after = [found["steps"][f"prefix-{found[k]}"]["rows"][0] for k in ("low", "high")]
    cell = found["cell"]
    left, right = [cell["scores"]["rows"][cell[k]] for k in ("left", "right")]
    return [pack(question, before, after), pack(question, left, right), *exchanges(question, found)]


def captures(report):
    results = report["results"]
    for section, (left, right) in (PAIRS | LOCAL).items():
        if left in results and right in results:
            yield section, [pack(*items) for items in zip(
                report["questions"], results[left]["rows"], results[right]["rows"], strict=True)]
    if "isolation" in report:
        isolated = report["isolation"]
        question = report["questions"][isolated["sample_id"]]
        yield "exchange", exchanges(question, isolated)
    if "gain" in report:
        found = report["gain"]
        yield "gain", gains(report["questions"][found["sample_id"]], found)


def verify_layouts(pinned):
    records = json.loads(subprocess.check_output(
        ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Layouts.lean"],
        cwd=ROOT, text=True))
    expected = [[int.from_bytes(pinned[key][i], "little") for key in LOCAL] for i in [2, 3, 4, 14]]
    if records != expected:
        raise ValueError("layout records differ from the certified answers")


def verify_mercury(pinned):
    import mercury
    manifest = mercury.unpack()[0]
    if pinned["gain"][1] != mercury.packed(manifest):
        raise ValueError("cell records differ from the full Mercury capture")


def verify(report):
    pinned = load(report["family"])
    for section, records in captures(report):
        if pinned[section] != records:
            raise ValueError(f"score records changed in {section}")
    if report["family"] == "qwen25":
        if "both" in report["results"]:
            verify_layouts(pinned)
        if "gain" in report:
            verify_mercury(pinned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=EXCHANGES)
    parser.add_argument("--section", choices=[*PAIRS, "exchange", "gain", *LOCAL])
    args = parser.parse_args()
    if args.family == "qwen3" and args.section in LOCAL:
        parser.error("the local swaps use Qwen2.5")
    sys.path.insert(0, str(HERE.parent / "arc"))
    import prove

    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice"], cwd=ROOT,
                   check=True, stdout=sys.stderr)
    for family in [args.family] if args.family else EXCHANGES:
        pinned = load(family)
        if family == "qwen25":
            if args.section is None or args.section in LOCAL:
                verify_layouts(pinned)
            if args.section in (None, "gain"):
                verify_mercury(pinned)
        for section, records in pinned.items():
            if args.section and args.section != section:
                continue
            with tempfile.TemporaryDirectory(prefix="arc-score-") as directory:
                result = prove.replay(records, 0, Path(directory))
            # The documented ±1/32 bound for all retained subsets.
            if section == "exchange" and int(result["radius_units"]) < 2**144:
                raise ValueError("exchange margin below 1/32")
            _, left, right, changed, lost, gained, other = prove.summary(records)
            print(json.dumps(dict(family=family, section=section, rows=len(records),
                                  left_hits=left, right_hits=right,
                                  changed=changed, lost=lost, gained=gained, other=other,
                                  radius_units=result["radius_units"], proof=result["proof"])), flush=True)


if __name__ == "__main__":
    main()
