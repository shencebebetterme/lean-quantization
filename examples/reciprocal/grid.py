#!/usr/bin/env python3
"""All promoted signed-byte inputs at all positive signed-byte scales."""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from graphs import Engine, PROVIDERS, ROUTES, digest, graph, oracle, require, write


def matrix(provider):
    session = Engine(provider)
    x = np.arange(-128, 128, dtype="<f4")
    reference, reciprocal, changes = [], [], []
    differing = 0
    for d in range(1, 128):
        a, b, q, r = oracle(x, d)
        reference.append(q)
        reciprocal.append(r)
        differing += int((a != b).sum())
        for i in np.flatnonzero(q != r):
            changes.append(dict(x=int(x[i]), d=d, direct=int(q[i]), multiply=int(r[i]),
                                divide_bits=int(a.view("<u4")[i]), multiply_bits=int(b.view("<u4")[i])))
    direct, multiply = map(np.stack, (reference, reciprocal))
    results = {}
    for method in ROUTES:
        dynamic = session.compile(graph(method))
        fixed, variable = [], []
        for d in range(1, 128):
            feeds = {"x": x}
            m = graph(method, d)
            fixed.append(session.compile(m)(feeds))
            variable.append(dynamic(dict(x=x, s=np.array(d, "<f4"))))
            if provider == "off":
                initial = ReferenceEvaluator(m).run(None, feeds)[0]
                expected = multiply if method == "Reciprocal" else direct
                require(initial.tobytes() == expected[d-1].tobytes(), f"ONNX reference diverged at {method}/{d}")

        for name, data in (("constant", fixed), ("dynamic", variable)):
            observed = np.stack(data)
            require(observed.shape == direct.shape and observed.dtype == np.int8, "output type or shape")
            delta = [dict(d=int(j+1), x=int(i-128), expected=int(direct[j,i]), observed=int(observed[j,i]))
                     for j, i in np.argwhere(observed != direct)]
            results[method + "/" + name] = dict(sha256=digest(observed), vs_div=len(delta),
                                                vs_mul=int((observed != multiply).sum()), changes=delta)
        print(provider, method, "done", flush=True)
    return dict(provider=provider, **session.finish(), onnx=onnx.__version__, numpy=np.__version__,
                pairs=direct.size, fp32_changes=differing, changes=changes, direct_sha256=digest(direct),
                reciprocal_sha256=digest(multiply), results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("provider", choices=PROVIDERS)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    write(args.output, matrix(args.provider))
