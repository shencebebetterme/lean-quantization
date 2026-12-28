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
PAIRS = {"disabled": ("stock", "perm"),
         "optimized": ("optimized-stock", "optimized-perm"),
         "cross": ("perm", "native-perm")}
STRIDE = 44


def unpack(family, data):
    groups = {}
    for key, count in {**dict.fromkeys(PAIRS, 32), "exchange": EXCHANGES[family]}.items():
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


def captures(report):
    results = report["results"]
    for section, (left, right) in PAIRS.items():
        if left in results and right in results:
            yield section, [pack(*items) for items in zip(
                report["questions"], results[left]["rows"], results[right]["rows"], strict=True)]
    if "isolation" in report:
        isolated = report["isolation"]
        question = report["questions"][isolated["sample_id"]]
        variants = isolated["exchange"]["records"]
        clean = variants["keep-none"]["rows"][0]
        keys = sorted(variants, key=lambda k: (k.count("-") if k != "keep-none" else 0, k))
        yield "exchange", [pack(question, variants[key]["rows"][0], clean) for key in keys]


def verify(report):
    pinned = load(report["family"])
    for section, records in captures(report):
        if pinned[section] != records:
            raise ValueError(f"score records changed in {section}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=EXCHANGES)
    parser.add_argument("--section", choices=[*PAIRS, "exchange"])
    args = parser.parse_args()
    sys.path.insert(0, str(HERE.parent / "arc"))
    import prove

    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice"], cwd=ROOT,
                   check=True, stdout=sys.stderr)
    for family in [args.family] if args.family else EXCHANGES:
        for section, records in load(family).items():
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
