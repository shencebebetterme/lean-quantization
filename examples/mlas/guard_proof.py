"""Offline evidence for Qwen2.5 zero-row and adjacent-pair corrections."""

import argparse
from itertools import accumulate
import json
import lzma
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from arc_proof import load
from direct import COLS, TOKENS, VOCAB, WIDTH, digest, require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "guard"
COUNT = 2002
MODES = ("row", "pair", "exact")
PAIRS = {
    "rows": ("stock", "guest-row"),
    "pairs": ("guest-row", "guest-pair"),
    "residual": ("guest-pair", "guest-exact"),
    "native-rows": ("native-raw", "native-row"),
    "native-pairs": ("native-row", "native-pair"),
    "native-residual": ("native-pair", "native-exact"),
}
MANIFEST = "608fc88cb4d7e2810fc87b20ea462fc57e17ba182cb9cc89f4621f4b804f1a7e"


def metadata():
    raw = (DATA / "manifest.json").read_bytes()
    require(digest(raw) == MANIFEST, "guard manifest changed")
    return json.loads(raw)


def xor(a, b):
    require(len(a) == len(b), "projection length mismatch")
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")


def expand(integer, delta, scores):
    n = COUNT*COLS*4
    require(len(integer) == COUNT*(WIDTH+1)+n and len(delta) == 3*n, "invalid guard tensor sizes")
    require(len(scores) == 2*VOCAB*4, "invalid vocabulary size")
    raw = integer[-n:]
    changed = {f"{name}.i32": xor(raw, delta[i*n:(i+1)*n]) for i, name in enumerate(MODES)}
    return {"activation.u8": integer[:COUNT*WIDTH], "points.u8": integer[COUNT*WIDTH:-n],
            "raw.i32": raw, **changed, "scores.f32": scores}


def unpack():
    integer, delta, left, right = [lzma.decompress((DATA/f"{name}.xz").read_bytes())
                                  for name in ("input", "delta", "pair", "exact")]
    return expand(integer, delta, left+right)


def groups(meta):
    raw = (DATA/"choices.bin").read_bytes()
    require(len(raw) == 44*32*len(PAIRS) and digest(raw) == meta["choices_sha256"], "bad choice records")
    items = [raw[i:i+44] for i in range(0, len(raw), 44)]
    return {key: items[i*32:(i+1)*32] for i, key in enumerate(PAIRS)}


def verify(meta, arrays, records):
    require(meta["tensors"] == {k: digest(v) for k, v in arrays.items()}, "different guard tensors")
    pinned = load("qwen25")
    require(meta["prompts_sha256"] == json.loads((HERE/"arc.json").read_text())["prompts_sha256"],
            "different ARC prompts")
    lengths = meta["lengths"]
    require(len(lengths) == 32 and sum(lengths) == COUNT and sum(lengths[:17]) == 1270 and
            lengths[17] == 43, "different prompt boundaries")
    for i in range(32):
        stock = pinned["adjacent"][i]
        for key in PAIRS:
            require(stock[:2] == records[key][i][:2], "different question labels")
        for a, b in (("rows", "pairs"), ("pairs", "residual"),
                     ("native-rows", "native-pairs"), ("native-pairs", "native-residual")):
            require(records[a][i][3] == records[b][i][2] and records[a][i][24:] == records[b][i][4:24],
                    "inconsistent shared option words")
        require(stock[:3] == records["rows"][i][:3] and stock[4:24] == records["rows"][i][4:24] and
                stock[3] == records["residual"][i][3] and stock[24:] == records["residual"][i][24:],
                "stock or adjacent control scores differ")
    words = [struct.unpack_from("<I", arrays["scores.f32"], 4*(t*VOCAB+j))[0]
             for t in range(2) for j in TOKENS]
    record = struct.pack("<4B10I", 3, 1, 0, 1, *words[:4], 0xff7fffff, *words[4:], 0xff7fffff)
    require(records["residual"][17] == record, "sample 17 vocabulary and options differ")
    return record


def lean(data, path):
    for name, body in data.items():
        (path/name).write_bytes(body)
    return subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                           HERE/"GuardTrace.lean", path], cwd=ROOT, text=True, stdout=subprocess.PIPE)


def certify(meta, data, records):
    expected = verify(meta, data, records)
    with tempfile.TemporaryDirectory(prefix="guard-") as tmp:
        verdict = lean(data, Path(tmp))
    if verdict.returncode:
        print(verdict.stdout, file=sys.stderr)
        verdict.check_returncode()
    record, *starts = json.loads(verdict.stdout)
    require(record.to_bytes(44, "little") == expected, "incorrect Lean score record")
    require(starts == [0, *accumulate(meta["lengths"])], "different Lean prompt boundaries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", action="store_true", help="independent replay of all 192 four-choice pairs")
    args = parser.parse_args()
    meta, data = metadata(), unpack()
    records = groups(meta)
    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice"], cwd=ROOT, check=True)
    certify(meta, data, records)
    print(json.dumps(dict(rows=COUNT, columns=COLS, row=347, pair=1961, exact=1970, missed=9,
                          sample=17, only_change=[15, 62], values=[1125, 252],
                          winners=[362, 425], options=["A", "B"], gold="B")))
    if args.proof:
        sys.path.insert(0, str(HERE.parent/"arc"))
        import prove
        for key, items in records.items():
            with tempfile.TemporaryDirectory(prefix="guard-records-") as tmp:
                result = prove.replay(items, 0, Path(tmp))
            _, left, right, changed, lost, gained, _ = prove.summary(items)
            print(json.dumps(dict(section=key, left=left, right=right, changed=changed,
                                  gained=gained, lost=lost, proof=result["proof"])), flush=True)


if __name__ == "__main__":
    main()
