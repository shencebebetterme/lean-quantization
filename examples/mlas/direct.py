"""Offline Qwen2.5 zero-row interventions. Requires the pinned Lean toolchain."""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import arc_proof

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "direct"
TOKENS = (362, 425, 356, 422)
WIDTH, COLS, VOCAB = 4864, 896, 151936
# Small groups keep QEMU workers independent. Each starts and ends
# with the zero adjustment and repeats all individual edits in reverse.
GROUPS = {
    3: [[24, 78, 61], [18, 22, 36], [47, 63, 67], [72, 73, 75], [77, 86, 88]],
    10: [[44, 49, 54, 59, 2], [20, 24, 40, 58, 60]],
    14: [[7, 12, 16, 22, 31], [37, 26, 33]],
    21: [[34, 21, 22, 26, 27], [29, 42]],
    24: [[7, 8]],
}
KEY = {3: 78, 10: 44, 14: 12}
MANIFEST = "d66c84a1c2b505e9eeb7b2ebee9fd21946364999b991b05226f32c27be0f81fa"


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def positions(i):
    return sorted(r for group in GROUPS[i] for r in group)


def manifest():
    raw = (DATA / "manifest.json").read_bytes()
    require(digest(raw) == MANIFEST, "changed direct-intervention manifest")
    return json.loads(raw)


def unpack(i):
    integers = lzma.decompress((DATA / f"{i}-integers.xz").read_bytes())
    if i not in KEY:
        return integers, {}
    return integers, {r: lzma.decompress((DATA / f"{i}-{name}.xz").read_bytes())
                      for r, name in [(-1, "stock"), (KEY[i], KEY[i])]}


def record(case, route, r):
    a, b = (case[route][str(j)] for j in (-1, r))
    return struct.pack("<4B10I", 3, case["gold"], a["answer"], b["answer"],
                       *a["bits"], 0xff7fffff, *b["bits"], 0xff7fffff)


def verify_controls(i, case, pinned):
    runs = case["controls"]
    require(runs["stock"] == {k: case["guest"]["-1"][k] for k in runs["stock"]},
            "stock and no-op captures differ")
    for group, (a, b) in ({"disabled": ("stock", "perm")} | arc_proof.LOCAL).items():
        expected = struct.pack("<4B10I", 3, case["gold"], runs[a]["answer"], runs[b]["answer"],
                               *runs[a]["bits"], 0xff7fffff, *runs[b]["bits"], 0xff7fffff)
        require(expected == pinned[group][i], f"changed {a} or {b} control")


def verify(i, case, integers, scores):
    n, z = case["rows"], case["zero"]
    require(z in (252, 253) and case["groups"] == GROUPS[i], "unexpected sample or zero point")
    delta = 134*z-32768
    size = n*COLS*4
    a = integers[:n*WIDTH]
    require(all(digest(a) == h for h in case["activation_sha256"].values()), "activation bytes changed")
    rows = [r for r in range(n) if a[r*WIDTH:(r+1)*WIDTH] == bytes([z])*WIDTH]
    require(rows == positions(i), "different set of zero rows")
    require(len(integers) == len(a)+(1+len(rows))*size, "wrong integer capture length")
    require(scores.keys() == ({-1, KEY[i]} if i in KEY else set()), "missing vocabulary capture")
    raw = integers[len(a):len(a)+size]
    data = {"activation.u8": a, "before.i32": raw}
    expected_row = struct.pack("<896i", *([0]*62 + [delta] + [0]*(COLS-63)))
    for j, r in enumerate([-1, *rows]):
        item = case["guest"][str(r)]
        pos = len(a)+j*size
        actual = integers[pos:pos+size]
        require(digest(actual) == item["changed_sha256"], "changed output checksum")
        if "native" in case:
            require(digest(actual) == case["native"][str(r)]["changed_sha256"],
                    "different native projection")
        if r >= 0:
            require(raw[r*COLS*4:(r+1)*COLS*4] == expected_row, "unexpected raw zero row")
            expected = bytearray(raw)
            struct.pack_into("<i", expected, (r*COLS+62)*4, 0)
            require(actual == expected, "unexpected integer edits")
        if r in scores:
            logits = scores[r]
            require(len(logits) == 4*VOCAB and digest(logits) == item["logits_sha256"],
                    "changed vocabulary bytes")
            bits = [struct.unpack_from("<I", logits, k*4)[0] for k in TOKENS]
            require(item["bits"] == bits, "changed choice bits")
            data["logits.f32"] = data.get("logits.f32", b"") + logits
            if r >= 0:
                data["after.i32"] = actual
    return data


def check_all(cases):
    pinned = arc_proof.load("qwen25")
    data = {}
    for i in GROUPS:
        case = cases[str(i)]
        verify_controls(i, case, pinned)
        row = verify(i, case, *unpack(i))
        if i in KEY:
            data[i] = row
    return data


def lean(data, work):
    for i, fields in data.items():
        path = work / str(i)
        path.mkdir(exist_ok=True)
        for name, body in fields.items():
            (path / name).write_bytes(body)
    return subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                           HERE / "Direct.lean", work], cwd=ROOT, text=True, stdout=subprocess.PIPE)


def replay(cases, key, work):
    sys.path.insert(0, str(HERE.parent / "arc"))
    import prove
    rows = [record(cases[str(i)], key, r) for i in GROUPS for r in positions(i)]
    path = work / key
    path.mkdir()
    result = prove.replay(rows, 0, path)
    _, left, right, changed, lost, gained, _ = prove.summary(rows)
    print(json.dumps(dict(route=key, pairs=len(rows), base_hits=left, test_hits=right, changed=changed,
                          gained=gained, lost=lost, proof=result["proof"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", action="store_true", help="independently replay the 84 four-choice pairs")
    args = parser.parse_args()
    cases = manifest()["cases"]
    data = check_all(cases)
    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice", "Quantization.Pair.Zero"],
                   cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="direct-") as temp:
        work = Path(temp)
        verdict = lean(data, work)
        if verdict.returncode:
            print(verdict.stdout, file=sys.stderr)
            verdict.check_returncode()
        words = json.loads(verdict.stdout)
        for i, (packed, base, test) in zip(KEY, words, strict=True):
            case = cases[str(i)]
            r = KEY[i]
            require(packed.to_bytes(44, "little") == record(case, "guest", r) and
                    [base, test] == [case["guest"][str(j)]["top"] for j in (-1, r)],
                    "different certified answer")
            print(json.dumps(dict(id=case["id"], cells=case["rows"]*COLS, only_change=[r, 62],
                                  values=[134*case["zero"]-32768, 0], winners=[base, test],
                                  gold="ABCD"[case["gold"]])))
        if args.proof:
            for route in ("guest", "native"):
                replay(cases, route, work)


if __name__ == "__main__":
    main()
