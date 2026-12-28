"""Verify stock ORT on all six development anchors under emulated Haswell-v2."""
from plan import ASR, HERE, read, require
from common import PARTS, ROOT, WORK, acquire, corpus, decoder, digest, fingerprint, masks
from locked import DECISION, frozen
from policy import PLAN
from evidence import save
from graphs import MODEL_HASH
from measure import divergence

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import onnxruntime.capi.onnxruntime_pybind11_state as runtime
import recognize as r

MLAS = ASR.parent / "mlas"
sys.path.insert(1, str(MLAS))
from audit import check_trace
from verify import launch
sys.path.remove(str(MLAS))

FEATURES = dict(avx2="1", fma="1", xcr0="0x7", avx512f="0", avx512vnni="0",
                avxvnni="0", avxvnniint8="0", amxtile="0")
FRAGMENTS = dict(signed=["U8S8"], repair=["U8S8", "U8U8"], recode=["U8U8"])


def models(graphs, stock):
    expected = frozen()
    for part in PARTS:
        require(digest(stock / f"{part}.onnx") == expected["parts"][part]["stock"], "wrong mixed ONNX")
        for key in ("signed", "recode"):
            path = graphs / f"{part}.{key}.onnx"
            require(digest(path) == MODEL_HASH[path.name], f"wrong {path.name}")


def controls(cache, graphs, stock, work, qemu):
    guest = [qemu, "-cpu", "Haswell-v2"]
    cpu = work / "cpu"
    subprocess.run(["cc", "-O2", MLAS / "cpu.c", "-o", cpu], check=True)
    capability = subprocess.check_output([*guest, cpu], text=True)
    require(dict(s.split("=") for s in capability.split()) == FEATURES, "wrong emulated CPU")
    require(ort.__version__ == "1.24.4" and "2d924974ef" in ort.get_build_info(), "wrong ORT wheel")
    for route, fragments in FRAGMENTS.items():
        trace = work / f"{route}.asm"
        launch(guest, [HERE / "guest_runner.py", cache, graphs, stock, work, route], trace=trace)
        check_trace(trace, set(fragments))
        trace.unlink()
    return dict(decision=DECISION, qemu=subprocess.check_output([qemu, "--version"], text=True).splitlines()[0],
                qemu_sha256=digest(qemu), guest="Haswell-v2", cpu=FEATURES, fragments=FRAGMENTS,
                ort=ort.__version__, build=ort.get_build_info(), ort_extension_sha256=digest(Path(runtime.__file__)))


def row(work, i, uid, sample, tok, normalize, mask):
    text, size, features = sample
    traces, observations = {}, {}
    for route in FRAGMENTS:
        record = read(work / f"{route}-{i}.json")
        raw = np.load(work / f"{route}-{i}.npy", allow_pickle=False)
        visible = np.stack([r.masked(x, mask[int(j > 0)]) for j, x in enumerate(raw)])
        ids, hashes = record["tokens"], record["hashes"]
        require(record["features"] == fingerprint(features) and hashes["raw"] == fingerprint(raw) and
                hashes["tokens"] == fingerprint(np.asarray(ids, dtype="<u4")) and
                hashes["masked"] == r.check_rows(visible, ids), "guest/host trajectory mismatch")
        words = normalize(tok.decode(ids, skip_special_tokens=True)).split()
        traces[route] = r.Trace(ids, words, raw, hashes)
        observations[route] = dict(tokens=ids, words=words, hashes=hashes)
    return dict(uid=uid, samples=size, features=fingerprint(features), reference=normalize(text).split(),
                observed=observations, versus_recode={k: divergence(t, traces["recode"])
                                                      for k, t in traces.items() if k != "recode"})


def main(cache, graphs, stock, out, qemu):
    acquire(cache, True, build_kit=False)
    models(graphs, stock)
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], check=True, cwd=ROOT)
    anchors = PLAN["anchors"]
    samples = {u: (t, n, x) for u, t, n, x in corpus(cache, anchors)}
    source = read(HERE / "decision/search.json")["inputs"]
    require([fingerprint(samples[u][2]) for u in anchors] == [r["features"] for r in source],
            "anchor features changed")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        np.save(work / "features.npy", np.stack([samples[u][2] for u in anchors]))
        info = controls(cache, graphs, stock, work, qemu)
        models(graphs, stock)
        tok, normalize = decoder(cache)
        mask = masks(cache)
        rows = [row(work, i, u, samples[u], tok, normalize, mask) for i, u in enumerate(anchors)]
        stats = save(out, rows, info)
    for key, counts in stats["systems"].items():
        print(key, counts["minimum_edits"], "edits,", counts["decisions"], "decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=WORK / "assets")
    p.add_argument("--graphs", type=Path, default=WORK / "run")
    p.add_argument("--stock", type=Path, default=WORK / "repair/stock")
    p.add_argument("--out", type=Path, default=WORK / "repair/guest")
    p.add_argument("--qemu", default="qemu-x86_64")
    a = p.parse_args()
    main(a.cache.resolve(), a.graphs.resolve(), a.stock.resolve(), a.out.resolve(),
         Path(shutil.which(a.qemu) or a.qemu).resolve(strict=True))
