"""Substitute one activation scale on the stock U8×U8 encoder. No signed matmul route."""
from plan import ASR, HERE, dump, load, read, require
from common import ROOT, WORK, acquire, corpus, decoder, digest, fingerprint, masks
from evidence import save
from measure import divergence
from stages import GUEST, TARGET, engine
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime.capi.onnxruntime_pybind11_state as runtime
from tokenizers import Tokenizer
import recognize as r

# Positive normal binary32 words from the unmodified DynamicQuantizeLinear output.
BITS = {"h": 0x3d5ff14b, "g": 0x3d5ff14f}
TRIALS = {"h": [0, 4, -1, 1, -2, 2, -3, 3, -4], "g": [4, 0]}
SHAPE = (1, 1500, 384)
INPUT = "observed_activation_scale"
MODEL = "encoder.recode.onnx"


def label(cpu, offset):
    return "recode" if cpu == "h" and offset == 0 else f"{cpu}{offset}".replace("-", "m")


def instrument(graphs, work):
    """Keep the measured DQL scale observable. Redirect its single consumer to a graph input."""
    m = onnx.load(graphs / MODEL)
    info = {v.name: v for v in onnx.shape_inference.infer_shapes(m).graph.value_info}
    nodes = m.graph.node
    outputs = {}
    for i in (189, 243, 259):
        require(nodes[i].op_type == "DynamicQuantizeLinear", "DQL moved")
        outputs.update({f"{name}{i}": value for name, value in
                        zip("xysz", [*nodes[i].input, *nodes[i].output], strict=True)})
    for i in (195, 196, 197, 245):
        require(nodes[i].op_type == "MatMulInteger", "projection moved")
        outputs[f"m{i}"] = nodes[i].output[0]
    users = [(i, j) for i, n in enumerate(nodes) for j, name in enumerate(n.input)
             if name == outputs["s243"]]
    require(users == [(244, 0)] and nodes[244].op_type == "Mul" and
            nodes[245].input[0] == outputs["y243"], "not the single scale edge")
    nodes[244].input[0] = INPUT
    m.graph.input.append(onnx.helper.make_tensor_value_info(INPUT, onnx.TensorProto.FLOAT, []))
    m.graph.output.extend(info[v] for v in outputs.values())
    onnx.checker.check_model(m)
    model = work / "probe.onnx"
    model.write_bytes(m.SerializeToString(deterministic=True))
    dump(work / "keys.json", list(outputs))
    return digest(model)


def run(cache, graphs, work, cpu):
    model = r.session(work / "probe.onnx")
    prefill, cached = engine(graphs, 1), engine(graphs, 2)
    tokenizer, mask = Tokenizer.from_file(str(cache / "tokenizer.json")), masks(cache)
    x = np.load(work / "features.npy", allow_pickle=False)
    keys = read(work / "keys.json")
    for offset in TRIALS[cpu]:
        bits = BITS["h"] + offset
        scale = np.array(bits, dtype="<u4").view("<f4")
        hidden, *observed = model.run(None, {"input_features": x, INPUT: scale})
        taps = dict(zip(keys, observed, strict=True))
        require(int(taps["s243"].view("<u4")) == BITS[cpu], "observed scale drift")
        t = r.decode(hidden, prefill, cached, mask, tokenizer, str)
        key = label(cpu, offset)
        np.savez(work / f"{key}.npz", raw=t.logits, **taps)
        dump(work / f"{key}.json", dict(bits=bits, tokens=t.tokens, hashes=dict(
             t.hashes, hidden=fingerprint(hidden))))
        print(key, "applied", hex(bits), len(t.tokens), "decisions", flush=True)


def integer(graphs, observed):
    """An independent centered int32 check on all 576,000 output cells."""
    graph = onnx.load(graphs / MODEL).graph
    a = observed["y243"]
    z = observed["z243"]
    _, b, _, bz = graph.node[245].input
    arrays = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer if v.name in (b, bz)}
    w, zero = arrays[b], arrays[bz]
    require(a.shape == SHAPE and w.shape == (384, 384) and z.shape == () and zero.shape == (384,)
            and a.dtype == z.dtype == w.dtype == zero.dtype == np.uint8, "wrong U8 projection shape")
    y = (a.astype(np.int32) - int(z)) @ (w.astype(np.int32) - zero)
    require(y.dtype == np.int32 and y.shape == SHAPE and
            y.tobytes() == observed["m245"].tobytes(), "wrong integer projection")


def inspect(cache, graphs, work, text, size, x, info):
    tok, normalize = decoder(cache)
    mask = masks(cache)
    baseline, _ = load(HERE / "stages")
    control = baseline[0]
    require(control["uid"] == TARGET and fingerprint(x) == control["features"], "wrong fixture")
    traces, observations, data, controls = {}, {}, {}, {}
    anchors = {}
    for cpu, offsets in TRIALS.items():
        for offset in offsets:
            key = label(cpu, offset)
            with np.load(work / f"{key}.npz", allow_pickle=False) as file:
                taps = dict(file)
            raw = taps.pop("raw")
            record = read(work / f"{key}.json")
            ids, h = record["tokens"], record["hashes"]
            scores = np.stack([r.masked(v, mask[int(j > 0)]) for j, v in enumerate(raw)])
            require(record["bits"] == BITS["h"] + offset and h["raw"] == fingerprint(raw)
                    and h["tokens"] == fingerprint(np.asarray(ids, dtype="<u4"))
                    and h["masked"] == r.check_rows(scores, ids), "inconsistent greedy capture")
            if record["bits"] == BITS[cpu]:
                original = control["streams"][control["route"]["recode" if cpu == "h" else "ggg"]]
                require(h == original["hashes"], "inserting the scale input disturbed a control")
                controls[cpu] = {k: v for k, v in taps.items() if k.endswith("259")}
            same = {k: fingerprint(v) for k, v in taps.items()
                    if not k.endswith("259") and k not in ("x243", "s243")}
            require(same == anchors.setdefault("shared", same), "earlier activations or int32 cells changed")
            upstream = dict(input=fingerprint(taps["x243"]), bits=int(taps["s243"].view("<u4")))
            require(upstream == anchors.setdefault(cpu, upstream), "override disturbed the upstream node")
            if key == "recode":
                integer(graphs, taps)
                info["zero"] = int(taps["z243"])
            require(taps["x259"].shape == taps["y259"].shape == SHAPE, "wrong downstream shape")
            data[key] = dict(bits=record["bits"], next_input=fingerprint(taps["x259"]),
                             next_bytes=fingerprint(taps["y259"]), next_zero=int(taps["z259"]),
                             next_scale=int(taps["s259"].view("<u4")),
                             next_changed=int(np.count_nonzero(taps["y259"] != controls["h"]["y259"])))
            words = normalize(tok.decode(ids, skip_special_tokens=True)).split()
            traces[key] = r.Trace(ids, words, raw, h)
            observations[key] = dict(tokens=ids, words=words, hashes=h)
    a, b = controls["h"], controls["g"]
    changes = []
    for loc in np.argwhere(a["y259"] != b["y259"]):
        coord = tuple(loc)
        changes.append(dict(index=loc.tolist(), host=int(a["x259"][coord].view("<u4")),
                            guest=int(b["x259"][coord].view("<u4")),
                            before=int(a["y259"][coord]), after=int(b["y259"][coord])))
    info.update(shared=anchors["shared"], measured={cpu: anchors[cpu] for cpu in "hg"},
                trials=data, crossings=changes)
    return dict(uid=TARGET, samples=size, reference=normalize(text).split(), features=fingerprint(x),
                observed=observations, versus_recode={k: divergence(t, traces["recode"])
                                                      for k, t in traces.items() if k != "recode"})


def main(cache, graphs, out, qemu):
    acquire(cache, True, build_kit=False)
    expected = read(ASR / "evidence/result.json")["metadata"]["graphs"]["models"]
    require(digest(qemu) == GUEST["qemu_sha256"] and digest(Path(runtime.__file__)) ==
            GUEST["ort_extension_sha256"] and all(digest(graphs / name) == value for name, value
            in expected.items() if name.endswith(".recode.onnx")), "different ORT, QEMU or U8 model")
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], cwd=ROOT, check=True)
    (_, text, size, x), = corpus(cache, [TARGET])
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        np.save(work / "features.npy", x)
        info = dict(stages_sha256=digest(HERE / "stages/result.json"), encoder=expected[MODEL],
                    probe=instrument(graphs, work))
        run(cache, graphs, work, "h")
        subprocess.run([qemu, "-cpu", "Haswell-v2", sys.executable, Path(__file__).resolve(),
                        "guest", cache, graphs, work], check=True)
        row = inspect(cache, graphs, work, text, size, x, info)
        stats = save(out, [row], info)
    for k, s in stats["systems"].items():
        print(k, s["minimum_edits"], "word errors", info["trials"][k]["next_changed"], "changed bytes")


if __name__ == "__main__":
    if sys.argv[1:2] == ["guest"]:
        run(*map(Path, sys.argv[2:5]), "g")
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--cache", type=Path, default=WORK / "assets")
        p.add_argument("--graphs", type=Path, default=WORK / "run")
        p.add_argument("--out", type=Path, default=WORK / "repair/scale")
        p.add_argument("--qemu", default="qemu-x86_64")
        a = p.parse_args()
        main(a.cache.resolve(), a.graphs.resolve(), a.out.resolve(),
             Path(shutil.which(a.qemu) or a.qemu).resolve(strict=True))
