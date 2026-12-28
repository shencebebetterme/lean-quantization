#!/usr/bin/env python3
"""Inspect or repair U8×S8 MatMulInteger sites under the adjacent-pair CPU contract."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import onnx

from lower import projections, rewrite, validate


def load(path):
    raw = path.read_bytes()
    model = onnx.load_model_from_string(raw)
    validate(not any(onnx.external_data_helper.uses_external_data(t)
                     for t in model.graph.initializer), "external initializers are outside this pass")
    onnx.checker.check_model(model)
    return model, sha256(raw).hexdigest()


def scan(model):
    weights, groups = projections(model, require_rank=False)
    layers, witness = [], None
    for indices in groups.values():
        for i in indices:
            node = model.graph.node[i]
            b = weights[node.input[1]].astype(np.int32)
            k, n = b.shape
            pair_sum = b[::2]+b[1::2]
            raw = pair_sum * 255
            defect = raw.clip(-32768, 32767) - raw
            lower = np.minimum(0, defect).sum(axis=0)
            upper = np.maximum(0, defect).sum(axis=0)
            count = int(np.count_nonzero(defect))
            if count and witness is None:
                r, j = np.argwhere(defect != 0)[0].tolist()
                witness = dict(index=i, column=j, k=[2*r, 2*r+1], activation=[255, 255],
                               weights=b[2*r:2*r+2, j].tolist(), raw=int(raw[r, j]),
                               error=int(defect[r, j]))
            layers.append(dict(index=i, name=node.name, output=node.output[0], group=indices[0],
                               k=k, n=n, pairs=k*n//2, unsafe=count,
                               columns_at_risk=int(np.count_nonzero(lower != upper)),
                               error_min=int(lower.min()), error_max=int(upper.max())))
    total = sum(n.op_type == "MatMulInteger" for n in model.graph.node)
    return dict(scope="adjacent pairs of constant symmetric S8 MatMulInteger, free U8 row",
                checked=len(layers), runtime_rhs_outside_scope=total-len(layers),
                groups=len(groups), pairs=sum(l["pairs"] for l in layers),
                unsafe=sum(l["unsafe"] for l in layers),
                columns=sum(l["n"] for l in layers),
                columns_at_risk=sum(l["columns_at_risk"] for l in layers), witness=witness,
                layers=sorted(layers, key=lambda l: l["index"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "check", "repair", "verify"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--pass", dest="transform", choices=("recode", "halves", "residual"))
    parser.add_argument("--candidate", type=Path, help="ONNX repair destination or file to verify")
    args = parser.parse_args()
    needs_rewrite = args.action in ("repair", "verify")
    if needs_rewrite != bool(args.transform) or needs_rewrite != bool(args.candidate):
        parser.error("supply both --pass and --candidate only for repair or verify")
    try:
        model, digest = load(args.model)
        result = scan(model)
        result["source_sha256"] = digest
        if needs_rewrite:
            regenerated = rewrite(model, args.transform).SerializeToString(deterministic=True)
            if args.action == "repair":
                with args.candidate.open("xb") as dest:
                    dest.write(regenerated)
            else:
                validate(regenerated == args.candidate.read_bytes(),
                         "candidate differs from the deterministic rewrite")
            result["pass"] = args.transform
            result["candidate_sha256"] = sha256(regenerated).hexdigest()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return int(args.action == "check" and result["unsafe"] > 0)
    except Exception as exc:
        print(f"guard: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
