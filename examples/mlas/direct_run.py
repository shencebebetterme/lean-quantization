"""One int32 correction at a time in the original Qwen2.5 layout."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

import direct
from arc_gain import certify_cell
from arc_scores import certify, summarize
from audit import check
from direct import COLS, GROUPS, KEY, TOKENS, VOCAB, WIDTH, digest, positions
from verify import HERE, launch, sha256

NODE = "/model/layers.3/mlp/down_proj/MatMul_quant"
CONTROLS = ("stock", "adjacent", "except", "both", "perm")


def graph(src, dest):
    """Restore the source bytes after deleting the single Add and its taps."""
    model = onnx.load(src)
    g = model.graph
    i, = [i for i, n in enumerate(g.node) if n.name == NODE]
    node = g.node[i]
    a, w, z, wz = node.input
    y, = node.output
    table = {v.name: v for v in g.initializer}
    weights = numpy_helper.to_array(table[w]).copy()
    check(weights.shape == (WIDTH, COLS) and weights.dtype == np.int8 and
          weights[2246:2248, 62].tolist() == [-7, -127] and not numpy_helper.to_array(table[wz]).any(),
          "unexpected layer 3 projection")
    names = {key for n in g.node for key in (*n.input, *n.output)}
    check(not names.intersection({"solo.raw", "solo.correction"}), "diagnostic name clash")
    node.output[0] = "solo.raw"
    g.node.insert(i+1, helper.make_node("Add", ["solo.raw", "solo.correction"], [y], name="solo.add"))

    def tensor(name):
        return helper.make_tensor_value_info(name, onnx.TensorProto.INT32, [1, "sequence_length", COLS])

    g.input.append(tensor("solo.correction"))
    g.output.extend([tensor("solo.raw"), tensor(y),
                     helper.make_tensor_value_info(a, onnx.TensorProto.UINT8, [1, "sequence_length", WIDTH]),
                     helper.make_tensor_value_info(z, onnx.TensorProto.UINT8, [])])
    if dest is None:
        fingerprint = digest(model.SerializeToString())
    else:
        onnx.save(model, dest)
        fingerprint = sha256(dest)
    del g.output[-4:]
    del g.input[-1]
    del g.node[i+1]
    g.node[i].output[0] = y
    check(digest(model.SerializeToString()) == sha256(src), "failed to restore the source graph")
    return fingerprint, weights


def key(i, group, route):
    return f"{route}-{i}-{group[0]}"


def collect(args, graphs, directory, prompts, library, routes):
    guest = [args.qemu, "-cpu", "Haswell-v2"]
    hashes, b = {}, None
    with tempfile.TemporaryDirectory(prefix="adjust-", dir=directory) as work:
        files = {route: Path(work)/f"{route}.onnx" for route in routes}
        for route, path in files.items():
            source = graphs["stock" if route == "guest" else "raw"]
            hashes[route], weights = graph(source, None if args.replay else path)
            if b is not None:
                np.testing.assert_array_equal(b, weights, strict=True)
            b = weights

        def run(item):
            i, group, route = item
            name = key(i, group, route)
            out = directory/f"{name}.npz"
            if args.replay or (args.resume and out.exists()):
                return
            spec = Path(work)/f"{name}.json"
            spec.write_text(json.dumps(dict(ids=prompts[i], positions=group)))
            temp = Path(work)/out.name
            argv = [HERE / "direct_worker.py", files[route], spec, temp]
            if route == "native":
                argv.extend(["--library", library])
            launch(guest if route == "guest" else [], argv)
            temp.replace(out)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, [(i, g, r) for i in GROUPS for g in GROUPS[i] for r in routes]))
    return hashes, b


def row(logits):
    check(logits.shape == (VOCAB,) and logits.dtype == np.dtype("<f4") and np.isfinite(logits).all(),
          "invalid vocabulary row")
    selected = logits[list(TOKENS)]
    return dict(logits_sha256=digest(logits), answer=int(selected.argmax()), top=int(logits.argmax()),
                bits=selected.view("<u4").tolist())


def measured(directory, i, route, n, reference):
    """Check all calls, including every unmodified word of the internal outputs."""
    snapshots, scores, activation, raw, zero = {}, {}, None, None, None
    for group in GROUPS[i]:
        with np.load(directory/f"{key(i, group, route)}.npz", allow_pickle=False) as data:
            order = [-1, *group, *group[::-1], -1]
            np.testing.assert_array_equal(data["positions"], np.asarray(order, "<i4"), strict=True)
            a, z, y, adjusted, last = (data[k] for k in ("activation", "zero", "raw", "changed", "scores"))
            check(a.shape == (len(order), n, WIDTH) and z.shape == (len(order),) and
                  a.dtype == z.dtype == np.uint8 and y.dtype == adjusted.dtype == np.dtype("<i4") and
                  y.shape == adjusted.shape == (len(order), n, COLS) and last.dtype == np.dtype("<f4") and
                  last.shape == (len(order), VOCAB) and np.isfinite(last).all(), "wrong intervention shapes")
            if activation is None:
                activation, raw, zero = a[0].copy(), y[0].copy(), int(z[0])
                check(zero in (252, 253), "wrong input zero point")
                rows = np.flatnonzero((activation == zero).all(axis=1)).tolist()
                check(rows == positions(i), "different zero rows")
                check(np.all(raw[rows, 62] == 134*zero-32768) and np.count_nonzero(raw[rows]) == len(rows),
                      "unexpected zero-row output")
            for r, x, point, before, after, logits in zip(order, a, z, y, adjusted, last, strict=True):
                check(point == zero and np.array_equal(x, activation) and np.array_equal(before, raw),
                      "inputs or raw integers changed")
                expected = raw.copy()
                if r >= 0:
                    expected[r, 62] = 0
                check(np.array_equal(after, expected), "unexpected integer intervention")
                check(snapshots.setdefault(r, after.tobytes()) == after.tobytes() and
                      scores.setdefault(r, logits.tobytes()) == logits.tobytes(), "repeat mismatch")
    check(reference.tobytes() == scores[-1], "zero adjustment changed original vocabulary")
    return activation, zero, snapshots, scores


def selected(questions, full):
    old, new = [[row(y)["answer"] for y in full[k]] for k in ("stock", "perm")]
    wrong = [i for i, q in enumerate(questions) if old[i] != q["gold"]]
    first = next(i for i in wrong if new[i] == questions[i]["gold"])
    offered = [i for i in wrong if int(full["stock"][i].argmax()) in TOKENS]
    check([first, *offered] == list(GROUPS), "different diagnostic selection")


def captures(directory, questions, full, routes):
    selected(questions, full)
    cases, files, rows = {}, {}, {}
    for i in GROUPS:
        q = questions[i]
        case = {k: q[k] for k in ("id", "split", "row", "gold", "prompt_sha256")}
        case.update(rows=q["length"], groups=GROUPS[i], activation_sha256={},
                    controls={k: row(full[k][i]) for k in CONTROLS})
        for route in routes:
            ref = full["stock" if route == "guest" else "native-raw"][i]
            a, z, snapshots, scores = measured(directory, i, route, q["length"], ref)
            check(case.setdefault("zero", z) == z, "different zero points")
            case["activation_sha256"][route] = digest(a)
            ordered = [-1, *positions(i)]
            case[route] = {str(r): dict(**row(np.frombuffer(scores[r], "<f4")),
                                        changed_sha256=digest(snapshots[r])) for r in ordered}
            rows.setdefault(route, []).extend(scores[r] for r in ordered)
            payload = a.tobytes()+b"".join(snapshots[r] for r in ordered)
            if route == "guest":
                key_scores = {k: scores[k] for k in (-1, KEY[i])} if i in KEY else {}
                files[i] = (payload, key_scores)
            else:
                check(payload == files[i][0], "native activation or projection tensors changed")
        cases[str(i)] = case
    return cases, files, rows


def certify_scores(directory, questions, rows, codes):
    items = [questions[i] for i in GROUPS for _ in [-1, *positions(i)]]
    widths = np.full(len(items), 4, dtype=np.uint8)
    widths.tofile(directory/"widths.u8")
    reports = {}
    for route, values in rows.items():
        body = b"".join(values)
        (directory/f"{route}.f32").write_bytes(body)
        scores = np.frombuffer(body, "<f4").reshape(len(items), VOCAB)
        reports[route] = summarize(directory, route, scores, items, codes, widths)
    certify(directory, reports)


def run(args, graphs, directory, prompts, questions, codes, full, library):
    check(codes[:4] == list(TOKENS), "wrong answer tokens")
    routes = ["guest", "native"] if "native-raw" in full else ["guest"]
    path = directory / "direct"
    path.mkdir(exist_ok=True)
    hashes, weights = collect(args, graphs, path, prompts, library, routes)
    expected = direct.manifest()
    check({r: expected["instrumented"][r] for r in routes} == hashes and
          expected["node"] == NODE and expected["weight_sha256"] == digest(weights), "changed probe graph")
    cases, files, rows = captures(path, questions, full, routes)
    for i in GROUPS:
        case = cases[str(i)]
        pinned = expected["cases"][str(i)].copy()
        if "native" not in routes:
            del pinned["native"]
            del pinned["activation_sha256"]["native"]
        check(case == pinned and files[i] == direct.unpack(i), f"changed intervention for {i}")
    certify_scores(path, questions, rows, codes)
    for i, r in KEY.items():
        case = cases[str(i)]
        data = direct.verify(i, case, *files[i])
        z = case["zero"]
        event = dict(position=r, column=62, channel=2246, undo=32768-134*z,
                     activation=[z, z], weight=[-7, -127])
        before, after = [np.frombuffer(data[k], "<i4").reshape(-1, COLS)
                         for k in ("before.i32", "after.i32")]
        a = np.frombuffer(data["activation.u8"], "u1").reshape(-1, WIDTH)
        certify_cell(path, event, before, after, a, weights, zero=z)
    return dict(instrumented=hashes, cases=cases)
