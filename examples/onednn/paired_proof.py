"""Verify the paired ARC decisions from the oneDNN archives without a model or inference runtime."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from arc_replay import ARCHIVE, HERE, require
import solo_replay as solo
import switch_records as switch

sys.path.insert(0, str(HERE.parent / "arc"))
import prove

ROOT = HERE.parents[1]


def switches(folder):
    switch.replay(folder)
    base = (ARCHIVE / "q3.bin").read_bytes()
    info = json.loads((folder / "q3switch.json").read_text())
    trials = switch.RECORD.iter_unpack((folder / "q3switch.bin").read_bytes())
    pairs = []
    for sample in switch.SAMPLES:
        original = base[44*sample:44*sample+44]
        for side in (0, 1):
            key = f"{sample}-{side}"
            before = original[4+20*side:24+20*side]
            for _ in range(info["sweeps"][key]["stats"]["cells"]):
                scores = next(trials)[6]
                header = bytes([3, original[1], original[2+side], switch.winner(scores)])
                pairs.append(header+before+scores+bytes.fromhex("ffff7fff"))
    require(next(trials, None) is None, "extra switch trials")
    return pairs


def zero_rows(folder):
    solo.replay(folder)
    ref = solo.archive()["cases"]
    runs = json.loads((folder / "solo.json").read_text())["runs"]
    data = solo.unpack((folder / "solo.bin").read_bytes(), runs)
    pairs = []
    for mode in solo.MODES:
        for i in solo.SAMPLES:
            key = str(i)
            measured = data[key][mode]
            for position in runs[mode]["cases"][key]["zeros"]:
                pairs.append(solo.record(ref[key]["gold"], measured["-1"], measured[str(position)]))
    return pairs


def check(folder, kind, *, lean):
    pairs = switches(folder) if kind == "switch" else zero_rows(folder)
    expected = json.loads((folder / f"{kind}-proof.json").read_text())
    _, verdict = prove.emit(pairs)
    require(verdict == {k: v for k, v in expected.items() if k != "proof"}, "paired record proof changed")
    if lean:
        fresh = certify(pairs)
        require(fresh == expected, "independent exported proof changed")
    return verdict


def certify(pairs):
    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice"], cwd=ROOT, check=True)
    with TemporaryDirectory() as tmp:
        return prove.replay(pairs, 0, Path(tmp))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("switch", "solo"))
    p.add_argument("--directory", type=Path, default=HERE / "evidence")
    p.add_argument("--lean", action="store_true", help="rebuild the proof and check its export with Nanoda")
    args = p.parse_args()
    print(json.dumps(check(args.directory, args.kind, lean=args.lean), indent=2))
