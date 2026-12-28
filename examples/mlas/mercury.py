"""Replay the zero-row intervention without NumPy, ONNX, QEMU or model weights."""

from hashlib import sha256
import json
import lzma
from pathlib import Path
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUNDLE = HERE / "mercury"
ROWS, WIDTH, COLS, VOCAB = 91, 4864, 896, 151936
SIZE = ROWS*COLS*4
TOKENS = (362, 425, 356, 422)
COUNTS = (0, 90, 45, 22, 33, 27, 24, 23, 24, 23)
EVENT = dict(position=24, channel=2246, activation=[253, 253], weight=[-7, -127],
             pair_sum=-33902, column=62, undo=-1134)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def call(count, raw, changed, scores):
    answer = [struct.unpack_from("<I", scores, 4*i)[0] for i in TOKENS]
    return dict(count=count, raw_sha256=digest(raw), changed_sha256=digest(changed),
                logits_sha256=digest(scores), answer_bits=answer)


def capture(report, cell, prompt, activation, observed):
    """Read the immutable inputs for the archive from a complete live capture."""
    before = report["steps"]["prefix-27"]
    after = report["steps"]["prefix-28"]
    calls = [call(k, a.tobytes(), b.tobytes(), c.tobytes()) for k, a, b, c in zip(
        cell["counts"], observed["raw"], observed["changed"], observed["scores"], strict=True)]
    require(cell["verified_zero_row"] and cell["zero_point"] == 253 and
            cell["event"] == EVENT and report["sample_id"] == 3 and
            (report["low"], report["high"]) == (27, 28), "unexpected site")
    for side, i in zip([before, after], (0, 1), strict=True):
        require(side["final_logits_sha256"] == calls[i]["logits_sha256"], "different endpoint")
    metadata = dict(question="Mercury_407327", sample_id=3, answer_tokens=list(TOKENS), gold=3,
                    prompt_sha256=digest(struct.pack("<92i", len(prompt), *prompt)),
                    node=report["node"], weight_sha256=report["projection"]["matrix"]["before_sha256"],
                    prefix27_sha256=before["model_sha256"], prefix28_sha256=after["model_sha256"],
                    graph_sha256=cell["model_sha256"], event=cell["event"], zero=cell["zero_point"],
                    zero_rows=cell["centered_zero_rows"], activation_sha256=digest(activation.tobytes()),
                    calls=calls)
    payload = activation.tobytes() + observed["raw"][0].tobytes() + observed["changed"].tobytes()
    return metadata, payload, {k: observed["scores"][COUNTS.index(k)].tobytes() for k in (23, 24)}


def unpack():
    body = (BUNDLE / "manifest.json").read_bytes()
    require(digest(body) == "b6d71d2a9c04cff36d59d5cb42aef96c7c2afb33319de25121dfafa58932edef",
            "changed Mercury metadata")
    manifest = json.loads(body)
    payload = lzma.decompress((BUNDLE / "integers.xz").read_bytes())
    scores = {k: lzma.decompress((BUNDLE / f"scores-{k}.xz").read_bytes()) for k in (23, 24)}
    return manifest, payload, scores


def bind(report, cell, prompt, activation, observed):
    """Used by arc.py --gain for Qwen2.5, including --replay."""
    expected = unpack()
    require(capture(report, cell, prompt, activation, observed) == expected,
            "live tensors, logits or provenance differ from the Mercury capture")
    verify(*expected)


def verify(manifest, payload, scores):
    """Check every recorded int32 cell, including endpoints and reverse calls."""
    require(len(payload) == ROWS*WIDTH+(1+len(COUNTS))*SIZE, "wrong integer archive length")
    require(set(scores) == {23, 24} and all(len(b) == 4*VOCAB for b in scores.values()),
            "wrong vocabulary size")
    activation, raw = payload[:ROWS*WIDTH], payload[ROWS*WIDTH:ROWS*WIDTH+SIZE]
    require(manifest["activation_sha256"] == digest(activation) and manifest["event"] == EVENT and
            manifest["zero"] == 253 and manifest["answer_tokens"] == list(TOKENS)
            and manifest["gold"] == 3, "wrong activation, event or labels")
    require(activation[2246:2248] == bytes([253, 0]) and all(
        activation[r*WIDTH+2246:r*WIDTH+2248] == bytes([253, 253]) for r in range(1, ROWS)),
        "wrong signed pair inputs")
    zero = [r for r in range(ROWS) if activation[r*WIDTH:(r+1)*WIDTH] == bytes([253])*WIDTH]
    require(zero == manifest["zero_rows"] and len(zero) == 15 and 24 in zero, "wrong centered rows")
    target = struct.pack("<896i", *([0]*62 + [1134] + [0]*(COLS-63)))
    require(all(raw[r*COLS*4:(r+1)*COLS*4] == target for r in zero), "wrong centered outputs")
    snapshots = {}
    for i, (k, row) in enumerate(zip(COUNTS, manifest["calls"], strict=True)):
        pos = ROWS*WIDTH+(i+1)*SIZE
        actual = payload[pos:pos+SIZE]
        require(row["count"] == k and row["raw_sha256"] == digest(raw) and
                row["changed_sha256"] == digest(actual), "inconsistent projection bytes")
        expected = bytearray(raw)
        for r in range(1, k+1):
            offset = (r*COLS+62)*4
            previous, = struct.unpack_from("<i", raw, offset)
            struct.pack_into("<i", expected, offset, previous-1134)
        require(actual == expected, f"unexpected correction at call {i}")
        if k in scores:
            require(row == call(k, raw, actual, scores[k]), "different score bytes")
            require(snapshots.setdefault(k, actual) == actual, "reverse call mismatch")
    return {"activation.u8": activation, "raw.i32": raw, "before.i32": snapshots[23],
            "after.i32": snapshots[24], "logits.f32": scores[23] + scores[24]}


def packed(manifest):
    items = {r["count"]: r["answer_bits"] for r in manifest["calls"]}
    return struct.pack("<4B10I", 3, 3, 0, 3, *items[23], 0xff7fffff, *items[24], 0xff7fffff)


def lean(data, path):
    for name, body in data.items():
        (path / name).write_bytes(body)
    return subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                           HERE / "Mercury.lean", path], cwd=ROOT, text=True, stdout=subprocess.PIPE)


def main():
    bundle = unpack()
    manifest = bundle[0]
    data = verify(*bundle)
    subprocess.run(["lake", "--wfail", "build", "Quantization.Choice", "Quantization.Pair.Zero"],
                   cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="mercury-") as tmp:
        verdict = lean(data, Path(tmp))
    verdict.check_returncode()
    require(int(verdict.stdout).to_bytes(44, "little") == packed(manifest), "wrong Lean score record")
    print(json.dumps(dict(question=manifest["question"], centered=manifest["zero_rows"],
                          counts=COUNTS, cells=ROWS*COLS, changed=[24, 62], values=[1134, 0],
                          full_vocab=VOCAB, winners=[362, 422], choices=["A", "D"], gold="D")))


if __name__ == "__main__":
    main()
