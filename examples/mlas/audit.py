"""Check a diagnostic copy with extra outputs against integer formulas."""

from collections import Counter
import hashlib
from pathlib import Path
import re

import numpy as np
import onnx


def check(condition, message):
    if not condition:
        raise ValueError(message)


def matmuls(model):
    return [n for n in model.graph.node if not n.domain and n.op_type == "MatMulInteger"]


def dynamic_names(model):
    weights = {t.name for t in model.graph.initializer}
    return {k for n in matmuls(model) for k in (*n.input, *n.output)} - weights


def expose(model, names, dest):
    # Add outputs only. Inferred types are copied to the new descriptors.
    info = onnx.shape_inference.infer_shapes(model).graph.value_info
    types = {t.name: t for t in info}
    initial = len(model.graph.output)
    model.graph.output.extend(types[name] for name in names)
    onnx.checker.check_model(model)
    onnx.save(model, dest)
    del model.graph.output[initial:]


def centered(a, b, za, zb):
    # K <= 1536, 1536 * 255^2 < 2^31, including all partial sums.
    check(a.dtype == za.dtype == np.uint8 and za.ndim == 0, "expected scalar U8 zero point")
    check(b.dtype == zb.dtype and b.dtype in (np.int8, np.uint8), "unexpected weight type")
    check(zb.shape in [(), (b.shape[-1],)], "unexpected B zero point")
    check(0 < a.shape[-1] == b.shape[-2] <= 1536, "unexpected contraction dimension")
    return np.einsum("...mk,...kn->...mn", a.astype(np.int32) - za, b.astype(np.int32) - zb)


def saturation(a, b):
    """Per-cell correction on *uncentered* products and affected flattened row IDs."""
    check(b.ndim == 2 and b.dtype == np.int8 and b.shape[0] % 2 == 0, "expected even K")
    # Opposite signs are safe. Same-sign weights with |b0+b1| <= 128
    # have magnitude at most 255 * 128, so only inspect the other pairs.
    k, n = b.shape
    x = a.reshape(-1, k).astype(np.int32)
    pair, col = np.nonzero(abs(b[::2].astype(np.int16) + b[1::2]) > 128)
    i = 2 * pair
    raw = x[:, i] * b[i, col] + x[:, i + 1] * b[i + 1, col]
    diff = np.clip(raw, -32768, 32767) - raw
    row, hit = np.nonzero(diff)
    correction = np.zeros((len(x), n), dtype=np.int32)
    # Multiple saturations in the same output can add up or cancel.
    np.add.at(correction, (row, col[hit]), diff[row, hit])
    return correction.reshape(*a.shape[:-1], n), row


def audit(original, model, names, taps, mask, *, saturated):
    with np.load(taps, allow_pickle=False) as values:
        inputs = {name: values[f"arr_{i}"] for i, name in enumerate(names)}
    digest = hashlib.sha256()
    for key in sorted(dynamic_names(original)):
        digest.update(inputs[key])

    stats = Counter()
    # On the native VNNI trajectory these counts are counterfactual.
    prefix = "observed_" if saturated else "hypothetical_"
    graphs = [(model, False)]
    if model is not original:
        graphs.append((original, True))
    for graph, net in graphs:
        # For repairs, also check each final projection using the original
        # weights and the observed unsplit activation and zero point.
        weights = {w.name: onnx.numpy_helper.to_array(w) for w in graph.graph.initializer}
        tensors = {**weights, **inputs}
        for node in matmuls(graph):
            if net and node.input[1] not in weights:
                continue
            a, b, za, zb = [tensors[k] for k in node.input]
            observed = inputs[node.output[0]]
            expected = centered(a, b, za, zb)
            if not net:
                stats["nodes"] += 1
                stats["cells"] += expected.size
                if b.dtype == np.int8:
                    correction, rows = saturation(a, b)
                    stats[prefix + "saturated_pairs"] += len(rows)
                    stats[prefix + "unmasked_pairs"] += int(mask.ravel()[rows].sum())
                    stats[prefix + "affected_cells"] += np.count_nonzero(correction)
                    stats[prefix + "unmasked_affected_cells"] += np.count_nonzero(correction[mask])
                    if model is original and stats["nodes"] == 1:
                        ij = (0, 0, 17)
                        pair = int(a[0, 0, 98:100].astype(np.int32) @ b[98:100, 17])
                        check(mask[0, 0] and pair == -35921 and int(za) == 136 and
                              expected[ij] == -16966 and correction[ij] == 3153,
                              "first query witness changed")
                        print("  query[0,0,17] pair", pair, "exact", expected[ij], "observed", observed[ij])
                    if saturated:
                        expected += correction
            else:
                stats["net_projections"] += 1
            np.testing.assert_array_equal(observed, expected, strict=True, err_msg=node.name)
    check(stats["nodes"] in (48, 84), "unexpected MatMulInteger count")
    if model is not original:
        check(stats["net_projections"] == 36, "missing repaired projections")
        check(stats[prefix + "saturated_pairs"] == 0, "saturation survived repair")
    if saturated:
        check(stats[prefix + "unmasked_affected_cells"] > 0, "missing saturation witness")
    print("  integer audit", dict(stats), "original boundaries", digest.hexdigest(), flush=True)
    return digest.hexdigest()


# Full row fragments in ORT 1.24.4 x86_64/QgemmU8X8KernelAvx2.S, including
# loads, broadcast and both vector accumulations. Excludes pack-only matches.
FRAGMENTS = {
    "U8S8": bytes.fromhex("c5fe6f06 c5fe6f4e20 c4e27d5817 c4e26d04d8 c4c165f5dc c5ddfee3 "
                         "c4e26d04d1 c4c16df5d4 c5d5feea"),
    "U8U8": bytes.fromhex("c4e27d3006 c4e27d304e10 c4e27d5817 c5edf5d8 c5ddfee3 "
                         "c5edf5d1 c5d5feea"),
}


def trace_fragments(lines, *, dynamic):
    """Identify translated fragments and those with a matching block entry."""
    found = set()
    insn = re.compile(rb"^0x([0-9a-f]+):\s+((?:[0-9a-f]{2} )+)")
    sites = {kind: set() for kind in FRAGMENTS}
    entries = set()
    traced = re.compile(rb"^Trace [0-9]+: 0x[0-9a-f]+ \[[0-9a-f]+/([0-9a-f]+)/")
    buf, pos, block = b"", None, None
    at_start = False
    for line in lines:
        match = insn.match(line)
        if not match:
            if dynamic and (entry := traced.match(line)):
                entries.add(int(entry[1], 16))
            at_start = dynamic and line.startswith(b"IN:")
            pos, block = None, None
            continue
        addr = int(match[1], 16)
        if addr != pos:
            buf, block = b"", addr if at_start else None
        at_start = False
        raw = bytes.fromhex(match[2].decode())
        buf = (buf + raw)[-64:]
        pos = addr + len(raw)
        for kind, sig in FRAGMENTS.items():
            if buf.endswith(sig):
                found.add(kind)
                if block is not None:
                    sites[kind].add(block)
    entered = {kind for kind, starts in sites.items() if entries & starts}
    return found, entered


def check_trace(path, signed, *, dynamic=False):
    import onnxruntime.capi.onnxruntime_pybind11_state as runtime

    code = Path(runtime.__file__).read_bytes()
    check(all(sig in code for sig in FRAGMENTS.values()), "unexpected ORT extension")
    with path.open("rb") as lines:
        found, entered = trace_fragments(lines, dynamic=dynamic)
    expected = {"U8U8", "U8S8"} if signed else {"U8U8"}
    check(found == expected, f"unexpected translated GEMM fragments {sorted(found)}")
    if dynamic:
        check(entered == expected, f"missing execution trace for {sorted(expected - entered)}")
        print("  QEMU entered blocks containing", sorted(found), flush=True)
    else:
        print("  QEMU translated", sorted(found), flush=True)
