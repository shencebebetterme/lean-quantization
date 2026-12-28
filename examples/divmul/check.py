#!/usr/bin/env python3
"""Recompute exact outputs, masks and guards without a model, network or runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"


def expect(test, why):
    if not test:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def div(a, d):
    return (-1 if a*d < 0 else 1) * (abs(a) // abs(d))


def sweep():
    before = bytearray()
    after = bytearray()
    mask = bytearray()
    for x in range(-128, 128):
        for d in range(-128, 128):
            if not d:
                continue
            a, b = div(1, d)*x, div(x, d)
            expect((a != b) == (1 < abs(d) <= abs(x)), "integer criterion")
            before.extend(struct.pack("<i", a))
            after.extend(struct.pack("<i", b))
            mask.append(int(a != b))
    expect(len(mask) == 65280 and sum(mask) == 32257, "sweep count")

    def fingerprint(y, m):
        return dict(int32_errors=sum(m), mask_sha256=sha(m), output_sha256=sha(y))

    return fingerprint(before, bytes(len(mask))), fingerprint(after, mask)


def validate(record, fingerprints, guarded):
    expect(record["opsets"] == [7, 13, 14, 20], "opset list")
    kinds = {"integer": 16, "winner": 16, "rank": 56, "round": 8, "safe": 136}
    for key in ("off", "basic", "all", "skip"):
        optimized = key in ("basic", "all")
        affected = optimized and not guarded
        expect(record["int32_opset14"][key] == fingerprints[int(affected)], key + " signed outputs")
        want = {}
        for kind, graphs in kinds.items():
            fused = graphs if affected or (optimized and kind in {"round", "safe"}) else 0
            want[kind] = dict(graphs=graphs, fused=fused, changed=0 if kind == "safe" else fused)
        want["integer"].update(pairs=16*65280, errors=16*32257 if affected else 0)
        expect(record["by_policy"][key] == want, key + " optimizer counts")


def narrow(v):
    return (v + 2**31) % 2**32 - 2**31


def verify_ov(record):
    for kind, n in (("integer", 16), ("winner", 16), ("rank", 56), ("round", 8), ("safe", 136)):
        item = record["counts"][kind]
        expect(item["graphs"] == n and item["changed"] == 0, "OpenVINO on " + kind)
    expect(record["counts"]["integer"]["errors"] == 0 and record["counts"]["integer"]["pairs"] == 1044480,
           "OpenVINO integer count")
    width = record["width_probe"]
    rows = list(zip(width["x"], width["d"], strict=True))
    expect(len(rows) == 9 and (1, 2**34+1) in rows, "missing width witness")
    wide = [div(1, d)*x for x, d in rows]
    small = [narrow(div(1, narrow(d))*narrow(x)) for x, d in rows]
    expect(wide == width["expected"] and small == width["observed"] and width["agrees_with_i32"] and
           sum(a != b for a, b in zip(wide, small, strict=True)) == width["changes"] == 5,
           "width probe")


def live():
    """Small smoke test for the older ONNX pin in this repository's backend CI."""
    import tempfile
    import numpy as np
    import repro
    from survey import inspect, integers, winner, floating, equal
    with tempfile.TemporaryDirectory() as tmp:
        for dtype in (np.int32, np.int64):
            for kind, cfg, data in [
                ("integer", {}, integers(dtype)), ("winner", {"decision": True}, winner(dtype)),
                ("rank", {"rank": 3}, floating(3, 1, 1)),
            ]:
                feeds, before, after = data
                m = repro.model(dtype if kind != "rank" else np.float32, **cfg)
                for pol in repro.POLICIES:
                    values, nodes = repro.execute(m, feeds, pol, Path(tmp) / "compiled.onnx")
                    fused = inspect(nodes, False, kind)
                    expect(fused == (pol in {"basic", "all"}), "changed ORT graph under " + pol)
                    expect(equal(values, after if fused else before), "ORT output under " + pol)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="also run six models in the pinned backend environment")
    args = p.parse_args()
    displayed = json.loads((EVIDENCE / "wheels.json").read_text())
    versions = [r["version"] for r in displayed["wheels"]]
    expect([int(v.split(".")[1]) for v in versions] == list(range(20, 33)), "release coverage")
    fingerprints = sweep()
    validate(displayed["observations"], fingerprints, False)
    validate(json.loads((EVIDENCE / "guarded.json").read_text()), fingerprints, True)
    verify_ov(json.loads((EVIDENCE / "ov_cpu.json").read_text()))
    if args.live:
        live()
    print("INT32 sweep: 32,257 / 65,280 changes. ArgMax 0 → 1. Shape [1, 1, 2] → [2].")
    print("Checked published counts and signed output fingerprints for", len(versions), "ORT releases.")
    print("Local guard: 0 integer or shape changes. All 144 eligible floating cases still fuse.")
    print("OpenVINO CPU: 0 changes on 232 small-input graphs, 5 / 9 on the width probe.")


if __name__ == "__main__":
    main()
