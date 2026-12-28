#!/usr/bin/env python3
"""Check exported decoder projections, including ONNX external data beyond 2 GiB."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx

from tensors import file_hash, inspect, profile, validate
from rewrite import edit, hashes, read_orders, summaries
from certify import check_obstruction, verify_target
from assets import write_json

METHODS = ("auto", "direct", "order", "recode", "hybrid")


def load_ort(path):
    """Require ORT to resolve imports and tensor types for the extension profile."""
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    return ort.__version__


def intact(w):
    for offset in range(0, len(w), 256):
        block = w[offset:offset+256]
        if np.any(abs(block[::2].astype("i2") + block[1::2]) > 128):
            return False
    return True


def new_directory(path):
    validate(not path.exists() and not path.is_symlink(), f"destination already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)


class Decoder:
    def __init__(self, source, *, extensions=False, require_all=False, tmp=None):
        self.path = source
        self.extensions = extensions
        self.tmp = tmp
        self.model, self.spans = inspect(source, extensions=extensions)
        self.weights, self.groups = profile(self.model, self.spans)
        selected = {i for ids in self.groups.values() for i in ids}
        excluded = [i for i, n in enumerate(self.model.graph.node)
                    if n.op_type == "MatMulInteger" and i not in selected]
        validate(not (require_all and excluded), "uncovered runtime weight")
        self.source = hashes(self.path, self.spans)
        self.metadata = dict(source=self.source, onnx=onnx.__version__, checked=len(selected),
                             dynamic_excluded=excluded, activation_groups=len(self.groups),
                             profile="ort" if extensions else "onnx")
        if extensions:
            self.metadata["onnxruntime"] = load_ort(source)

    def snapshot(self):
        return dict(**self.metadata, widths=summaries(self.model, self.groups, self.weights))

    def selection(self, method, plan):
        validate(method in METHODS, "unsupported repair method")
        if method in {"order", "hybrid"}:
            validate(plan is not None, f"{method} requires --plan")
            record = json.loads(plan.read_text(encoding="utf-8"))
            validate(record["model_sha256"] == self.source[self.path.name]["sha256"],
                     "order plan names a different source model")
            external = {name: v["sha256"] for name, v in self.source.items() if name != self.path.name}
            if "external_sha256" in record:
                validate(record["external_sha256"] == external, "plan names different external data")
            return method, read_orders(record, self.groups)
        validate(plan is None, "unexpected order plan")
        if method == "auto":
            # Keep the complete fan-out of an activation in a common representation.
            orders = {}
            for (_, k), sites in self.groups.items():
                if all(intact(self.weights[self.model.graph.node[i].input[1]]) for i in sites):
                    orders[sites[0]] = np.arange(k, dtype="<i8")
            return "hybrid", orders
        return method, {}

    def write(self, directory, method, plan=None, *, route="ort"):
        chosen, orders = self.selection(method, plan)
        action = edit(self.model, self.spans, self.groups, self.weights, directory,
                      method=chosen, route=route, orders=orders)
        return dict(**action, method=method, plan_sha256=file_hash(plan) if plan else None)

    def bound(self, path):
        """Hashes cover the entire file set, including ranges the rewrite never touches."""
        return hashes(path, {k: (path.parent/p.name, pos, size)
                             for k, (p, pos, size) in self.spans.items()})

    def checked(self, path, action):
        proof = verify_target(self.model, self.weights, self.groups, path,
                              extensions=self.extensions, tmp=self.tmp)
        if self.extensions and not action["plugin"]:
            load_ort(path)
        files = self.bound(path)
        validate(self.source == hashes(self.path, self.spans), "model changed during inspection")
        return dict(**self.metadata, transform=action, candidate=files, proof=proof)

    def direct(self):
        return self.checked(self.path, dict(method="direct", plugin=False))

    def repair(self, dest, method="auto", plan=None):
        new_directory(dest)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            directory = Path(work)
            action = self.write(directory, method, plan)
            result = self.checked(directory/"model.onnx", action)
            write_json(directory/"report.json", result)
            new_directory(dest)
            directory.rename(dest)
        return result

    def verify(self, dest, method="auto", plan=None):
        """Rebuild from source, compare every file and then check actual operands again."""
        validate(dest.is_dir() and not dest.is_symlink(), "missing candidate directory")
        path = dest/"model.onnx"
        with tempfile.TemporaryDirectory(dir=self.tmp) as work:
            directory = Path(work)
            action = self.write(directory, method, plan)
            expected = self.bound(directory/"model.onnx")
            for file in expected:
                validate((dest/file).is_file() and not (dest/file).is_symlink(),
                         f"candidate needs a regular {file}")
            validate(self.bound(path) == expected, "candidate differs from deterministic rewrite")
        return self.checked(path, action)

    def impossible(self, k, row):
        with tempfile.TemporaryDirectory(dir=self.tmp) as work:
            proof = check_obstruction(self.model, self.weights, self.groups, k, row,
                                      Path(work).resolve())
        return dict(**self.metadata, obstruction=proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["inspect", "direct", "repair", "verify", "obstruction"])
    p.add_argument("model", type=Path, help="source ONNX file")
    p.add_argument("--candidate", type=Path, help="new directory for repair, existing for verify")
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--plan", type=Path)
    p.add_argument("--ort-extensions", action="store_true", help="allow the tested ORT decoder profile")
    p.add_argument("--require-all", action="store_true", help="reject dynamic MatMulInteger weights")
    p.add_argument("--pivot", nargs=2, metavar=("K", "ROW"), type=int)
    p.add_argument("--tmp", type=Path, help="temporary disk for byte checks and regenerated files")
    args = p.parse_args()
    edit_mode = args.action in ("repair", "verify")
    if edit_mode != bool(args.candidate) or not edit_mode and (args.plan or args.method):
        p.error("repair and verify require --candidate and accept --method and --plan")
    if bool(args.pivot) != (args.action == "obstruction"):
        p.error("only obstruction requires --pivot K ROW")
    try:
        guard = Decoder(args.model, extensions=args.ort_extensions, require_all=args.require_all,
                        tmp=args.tmp)
        if args.action == "inspect":
            result = guard.snapshot()
        elif args.action == "direct":
            result = guard.direct()
        elif args.action == "obstruction":
            result = guard.impossible(*args.pivot)
        else:
            result = getattr(guard, args.action)(args.candidate, args.method or "auto", args.plan)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, onnx.checker.ValidationError) as e:
        sys.exit(f"Rejected: {e}")


if __name__ == "__main__":
    main()
