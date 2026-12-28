#!/usr/bin/env python3
"""Replay the Lean MiniLM proof, then test the compiled verifier without a solver."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BINARY = ROOT / ".lake/build/bin/qassign"
MODEL_SHA256 = "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"
SLICE_SHA256 = "c9d825428fdae70498be0e905a041fbdce52f7c3cc249e99da0d1800f8de3c66"


def certificate(n, p, u, v):
    return "".join(" ".join(map(str, row)) + "\n" for row in ((2 * len(p), n), p, u, v))


def invoke(tmp, data, text, code=0, expected=None, *, general=False):
    weights, cert = tmp / "case.bin", tmp / "case.txt"
    weights.write_bytes(data)
    cert.write_text(text, encoding="ascii")
    command = [BINARY, "--general"] if general else [BINARY]
    run = subprocess.run([*command, weights, cert], capture_output=True, text=True, timeout=30)
    if run.returncode != code:
        raise AssertionError(f"exit {run.returncode}, expected {code}: {run.stderr} {text[:100]}")
    if code:
        if run.stdout or not run.stderr:
            raise AssertionError("a failed check should emit only a diagnostic on stderr")
        return
    lines = text.splitlines()
    k, n, *scales = map(int, lines[0].split())
    before, best = expected
    want = dict(k=k, n=n, identity_cost=before, cost=best, optimal=True)
    if general:
        scale, = scales
        want.update(scale=scale, scaled_dual=scale*best, odd_cuts=len(lines)-3,
                    order=list(map(int, lines[1].split())))
    else:
        want.update(dual=best)
    if json.loads(run.stdout) != want:
        raise AssertionError(f"{run.stdout} != {want}")


def check_model(path, data):
    import onnx

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError("expected the pinned MiniLM int8 ONNX file")
    graph = onnx.load_from_string(raw).graph
    tensor, = [t for t in graph.initializer if t.name == "onnx::MatMul_977_quantized"]
    if tuple(tensor.dims) != (384, 384) or tensor.data_type != onnx.TensorProto.INT8:
        raise ValueError("unexpected initializer shape or type")
    expected = b"".join(tensor.raw_data[i*384+260:i*384+268] for i in range(8))
    if expected != data:
        raise AssertionError("Lean example differs from the ONNX initializer")
    print("Matched all 64 checked bytes against the pinned MiniLM initializer")


def check_sample(tmp, model):
    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run",
                    HERE / "MiniLM.lean", tmp], cwd=ROOT, check=True, timeout=120)
    w = (tmp / "weights.bin").read_bytes()
    s = (tmp / "certificate.txt").read_text(encoding="ascii")
    if hashlib.sha256(w).hexdigest() != SLICE_SHA256:
        raise AssertionError("unexpected 8x8 MiniLM sample")
    if model is not None:
        check_model(model, w)
    invoke(tmp, w, s, expected=(3, 1))
    p, u, v = [list(map(int, row.split())) for row in s.splitlines()[1:]]
    # Duplicate an odd row. Every selected edge remains tight.
    invoke(tmp, w, certificate(8, [2, 2, 3, 1], u, v), 1)
    invoke(tmp, w, certificate(8, [0, 2, 3, 4], u, v), 1)
    # A valid lower bound with a slack selected edge.
    invoke(tmp, w, certificate(8, p, [0, 1, 0, 1], v), 1)
    # All selected edges stay tight, and the dual total is still one.
    # The bound on the unselected edge (2, 0) now exceeds its zero cost.
    invoke(tmp, w, certificate(8, p, [1, 1, 1, 1], [0, -1, -1, -1]), 1)
    # Change one weight so the unselected edge (3, 0) costs zero.
    invoke(tmp, w[:51] + b"\0" + w[52:], s, 1)
    # Gauge shifts preserve all edge inequalities, even beyond 64 bits.
    shift = 10**80
    invoke(tmp, w, certificate(8, p, [x + shift for x in u],
                               [x - shift for x in v]), expected=(3, 1))
    for bad in ("", s + "0\n", s.replace("8 8", "7 8"), s.replace("8 8", "8 0"),
                s.replace("8 8", "8 9"), s.replace("-1", "1e3"), certificate(8, p, u, v[1:])):
        invoke(tmp, w, bad, 2)
    invoke(tmp, w[:-1], s, 2)
    invoke(tmp, w + b"\0", s, 2)


def check_small(tmp):
    """Exhaustively minimize each small assignment, then relax difference constraints."""
    rng = random.Random(724)
    for m, n in itertools.product(range(1, 7), (1, 7, 37)):
        rows = [[rng.randrange(-128, 128) for _ in range(n)] for _ in range(2*m)]
        data = bytes(x % 256 for row in rows for x in row)
        idx = range(m)
        c = [[sum(abs(x + y) > 128 for x, y in zip(rows[2*i], rows[2*j+1]))
              for j in idx] for i in idx]

        def cost(p):
            return sum(c[i][p[i]] for i in idx)

        p = min(itertools.permutations(idx), key=cost)
        v = [0] * m
        for _ in idx:
            v = [min(v[p[i]] + c[i][j] - c[i][p[i]] for i in idx) for j in idx]
        u = [c[i][p[i]] - v[p[i]] for i in idx]
        invoke(tmp, data, certificate(n, p, u, v), expected=(cost(idx), cost(p)))


def check_boundaries(tmp):
    # Include every signed-byte pair once in a K=2 matrix.
    grid = list(itertools.product(range(-128, 128), repeat=2))
    data = bytes(x % 256 for row in zip(*grid) for x in row)
    hits = sum(abs(x + y) > 128 for x, y in grid)
    invoke(tmp, data, certificate(len(grid), [0], [hits], [0]), expected=(hits, hits))
    for x, y in ((-128, 0), (-128, -1), (127, 1), (127, 2), (-128, -128), (127, 127)):
        hit = int(abs(x + y) > 128)
        invoke(tmp, bytes([x % 256, y % 256]), certificate(1, [0], [hit], [0]),
               expected=(hit, hit))
    # 768 pairs and 384 columns, forcing full scans of all 589,824 edges.
    m, n = 768, 384
    s = certificate(n, list(reversed(range(m))), [n]*m, [0]*m)
    invoke(tmp, bytes([128]) * (2*m*n), s, expected=(m*n, m*n))


def check_general(tmp):
    subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", HERE / "OddCut.lean"],
                   cwd=ROOT, check=True, timeout=120)

    def matrix(edges):
        # Every listed edge gets its own bad column.
        return bytes(100 if i in e else 0 for i in range(6) for e in edges)

    triangles = matrix(list(itertools.product(range(3), range(3, 6))))
    cert = "6 9 1\n0 1 2 3 4 5\n0 0 0 0 0 0\n1 111000\n"
    invoke(tmp, triangles, cert, expected=(1, 1), general=True)
    # Orientation and pair order may change. The complement is another valid odd cut.
    reverse = cert.replace("0 1 2 3 4 5", "5 4 3 2 1 0").replace("111000", "000111")
    invoke(tmp, triangles, reverse, expected=(1, 1), general=True)
    # Mutate an unselected edge while preserving the chosen cost and the dual total.
    invoke(tmp, b"\0" + triangles[1:], cert, 1, general=True)
    for bad in (cert.replace("0 1 2", "1 1 2"), cert.replace("1 111000", "2 111000"),
                cert.replace("111000", "100000")):
        invoke(tmp, triangles, bad, 1, general=True)
    for bad in ("", cert.replace("6 9 1", "6 9 0"), cert.replace("1 111000", "-1 111000"),
                cert.replace("111000", "11100"), cert.replace("111000", "111002"),
                cert.replace("0 1 2", "1 2")):
        invoke(tmp, triangles, bad, 2, general=True)

    # Dropping oddness would certify a false optimum. All edge bounds hold
    # and the chosen cost equals the dual, but a zero-cost pairing exists.
    even = matrix(list(itertools.product(range(2), range(2, 6))) + [(2, 3)])
    invoke(tmp, even, cert.replace("111000", "110000"), 1, general=True)
    legal = "6 9 1\n0 1 2 4 3 5\n0 0 0 0 0 0\n"
    invoke(tmp, even, legal, expected=(1, 0), general=True)

    data = (tmp / "weights.bin").read_bytes()
    unrestricted = "8 8 2\n0 2 1 7 3 5 4 6\n0 0 0 0 0 0 0 0\n"
    invoke(tmp, data, unrestricted, expected=(3, 0), general=True)


def check_generated_matchings(tmp):
    """Synthesize integer costs from known duals, encode each cost unit in one column."""
    rng = random.Random(1881)
    for k in (4, 6, 8, 10):
        order = rng.sample(range(k), k)
        vertices = [rng.randrange(2, 5) for _ in order]
        vertices[0] = -1
        cuts = []
        for i in range(0, k, 2):
            # Exactly one selected edge crosses this cut. The cuts may overlap.
            members = {order[i]}
            for j in range(0, k, 2):
                if i != j and rng.randrange(2):
                    members.update(order[j:j+2])
            cuts.append((rng.randrange(1, 4), members))

        def price(i, j):
            return vertices[i] + vertices[j] + sum(
                z for z, s in cuts if (i in s) != (j in s))

        def minimum(rows):
            if not rows:
                return 0
            return min(price(rows[0], rows[j]) + minimum(rows[1:j] + rows[j+1:])
                       for j in range(1, len(rows)))

        edges = [(i, j) for i in range(k) for j in range(i) for _ in range(price(i, j))]
        data = bytes(100 if i in e else 0 for i in range(k) for e in edges)
        scale = 3
        lines = [f"{k} {len(edges)} {scale}", " ".join(map(str, order)),
                 " ".join(str(scale*v) for v in vertices)]
        lines += [f"{scale*z} " + "".join(str(int(i in s)) for i in range(k)) for z, s in cuts]
        before = sum(price(i, i+1) for i in range(0, k, 2))
        invoke(tmp, data, "\n".join(lines), expected=(before, minimum(list(range(k)))), general=True)


def check_saved(tmp, path):
    # With a pinned ONNX file, check both policies against the original bytes.
    plan = tmp / "plan.json"
    seen = None
    for extra, size, best, cuts in [([], 24, 35487, 7), (["--independent"], 36, 27968, 5)]:
        subprocess.run([sys.executable, HERE / "general.py", path, plan, *extra],
                       check=True, timeout=300)
        report = json.loads(plan.read_text(encoding="utf-8"))
        groups = report["groups"]
        indices = sorted(i for g in groups for i in g["indices"])
        if (report["model_sha256"] != MODEL_SHA256 or report["identity_cost"] != 85238
                or report["cost"] != best or len(groups) != size
                or sum(g["odd_cuts"] for g in groups) != cuts
                or len(indices) != 36 or len(set(indices)) != 36
                or (seen is not None and indices != seen)):
            raise AssertionError("unexpected MiniLM matching results")
        seen = indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, help="also replay both policies on a local MiniLM ONNX file")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        check_sample(tmp, args.onnx)
        check_small(tmp)
        check_boundaries(tmp)
        check_general(tmp)
        check_generated_matchings(tmp)
        if args.onnx is not None:
            check_saved(tmp, args.onnx)
    print("qassign passed MiniLM, odd cuts, mutation, exhaustive small matching, byte and full-size tests")


if __name__ == "__main__":
    main()
