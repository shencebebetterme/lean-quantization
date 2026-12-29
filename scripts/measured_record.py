"""Compact, replayable records of all measured signed-byte positions."""

from fractions import Fraction
import hashlib
import json
import math
import re

MAX_POSITIONS = 2048
EDGE = ("shape", "input_scale_bits", "output_scale_bits", "input_zero_point", "output_zero_point")
RUNNERS = ("reference", "ORT_DISABLE_ALL", "ORT_ENABLE_ALL")


def record(report, frames, outputs):
    """Preserve the actual repeated observations. Never reconstruct them from the first sweep."""
    result = {"version": 1, "edge": {k: report["edge"][k] for k in EDGE},
              "versions": report["versions"], "source_sha256": report["source_sha256"],
              "probe_sha256": report["probe_sha256"], "inputs": frames.ravel().tolist(),
              **{k: outputs[k].tolist() for k in RUNNERS}, "target": None}
    if report["status"] == "measured_fit":
        result["target"] = {**report["candidate"], "sha256": report["target_sha256"],
                            "tosa": outputs["tosa"].tolist()}
    return (json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n").encode()


def require(test, message):
    if not test:
        raise ValueError(message)


def unique(items):
    obj = {}
    for key, value in items:
        require(key not in obj, f"duplicate field {key!r}")
        obj[key] = value
    return obj


def fields(obj, keys):
    require(type(obj) is dict and obj.keys() == set(keys), f"expected fields {sorted(keys)}")


def integer(value, lo, hi):
    require(type(value) is int and lo <= value <= hi, f"integer outside {lo}..{hi}")
    return value


def digest(expected, path=None):
    require(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected), "invalid SHA-256")
    if path is not None:
        with path.open("rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(65536), b""):
                h.update(block)
        require(h.hexdigest() == expected, f"artifact digest mismatch: {path}")


def scale(bits):
    require(type(bits) is str and re.fullmatch("0x[0-9a-f]{8}", bits), "invalid binary32 scale")
    raw = integer(int(bits, 16), 0x00800000, 0x7f7fffff)
    return ((1 << 23) + (raw % (1 << 23))) << (raw >> 23)


def decode(raw, source=None, probe=None, target=None):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    fields(data, ("version", "edge", "versions", "source_sha256", "probe_sha256",
                  "inputs", *RUNNERS, "target"))
    integer(data["version"], 1, 1)
    digest(data["source_sha256"], source)
    digest(data["probe_sha256"], probe)
    fields(data["versions"], ("onnx", "onnxruntime", "numpy", "tosa-tools"))
    require(all(type(s) is str and 1 <= len(s) <= 80 and s.isprintable()
                for s in data["versions"].values()), "invalid runtime versions")
    edge = data["edge"]
    fields(edge, EDGE)
    shape = edge["shape"]
    require(type(shape) is list and len(shape) <= 32, "invalid rank")
    n = math.prod(integer(d, 1, MAX_POSITIONS) for d in shape)
    half = n * ((255 + n) // n)
    require(2 * half <= MAX_POSITIONS, "too many measured positions")
    for k in ("input_zero_point", "output_zero_point"):
        integer(edge[k], -128, 127)
    ratio = Fraction(scale(edge["input_scale_bits"]), scale(edge["output_scale_bits"]))

    def positions(xs):
        require(type(xs) is list and len(xs) == 2 * half, "incomplete measured sweep")
        for x in xs:
            integer(x, -128, 127)

    for k in ("inputs", *RUNNERS):
        positions(data[k])
    ramp = [i % 256 - 128 for i in range(half)]
    require(data["inputs"] == ramp + ramp[::-1], "input order differs from the repeated sweep")
    arm = data["target"]
    if arm is not None:
        fields(arm, ("multiplier", "shift", "sha256", "tosa"))
        integer(arm["multiplier"], 1, 2**31 - 1)
        integer(arm["shift"], 2, 62)
        digest(arm["sha256"], target)
        positions(arm["tosa"])
    else:
        require(target is None, "record has no TOSA artifact")
    return data, ratio
