"""Post-hoc CPU crossover. Swap an encoder result and a complete prompt state on the same U8 model."""
from plan import ASR, HERE, dump, load, read, require
from common import PARTS, ROOT, WORK, acquire, corpus, decoder, digest, fingerprint, masks
from evidence import save
from measure import divergence
from policy import PLAN

import argparse
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnxruntime.capi.onnxruntime_pybind11_state as runtime
from tokenizers import Tokenizer

import recognize as r

TARGET = "4970-29095-0002"
MODES = ["".join(p) for p in product("hg", repeat=2)]
GUEST = read(HERE / "guest/result.json")["metadata"]


def engine(graphs, i):
    return r.session(graphs / f"{PARTS[i]}.recode.onnx", cached=i == 2)


def encode(graphs, work, cpu):
    x = np.load(work / "features.npy", allow_pickle=False)
    hidden = r.features_to_hidden(engine(graphs, 0), x)
    np.save(work / f"{cpu}.npy", hidden)


def prefill(graphs, work, cpu):
    model = engine(graphs, 1)
    for e in "hg":
        hidden = np.load(work / f"{e}.npy", allow_pickle=False)
        scores, state = r.decode_stage(model, r.START, hidden=hidden)
        np.savez(work / f"{e}{cpu}.npz", scores=scores, **state)


def prompt(work, mode):
    with np.load(work / f"{mode}.npz", allow_pickle=False) as data:
        state = dict(data)
    scores = state.pop("scores")
    require(set(state) == set(r.SELF + r.CROSS), "incomplete prompt state")
    marks = dict(raw=fingerprint(scores), cross=r.cache_digest(state, r.CROSS),
                 self=r.cache_digest(state, r.SELF))
    return scores, state, marks


def finish(cache, graphs, work, cpu):
    tok = Tokenizer.from_file(str(cache / "tokenizer.json"))
    mask = masks(cache)
    step = engine(graphs, 2)
    for mode in MODES:
        scores, state, marks = prompt(work, mode)
        t = r.complete(scores, state, step, mask, tok, str)
        np.save(work / f"{mode}{cpu}.npy", t.logits)
        dump(work / f"{mode}{cpu}.json", dict(tokens=t.tokens, hashes=t.hashes, prompt=marks))
        print(mode+cpu, len(t.tokens), "decisions", flush=True)


def compare(cache, work, text, samples, x, info):
    tok, normalize = decoder(cache)
    mask = masks(cache)
    hidden = {k: np.load(work / f"{k}.npy", allow_pickle=False) for k in "hg"}
    a, b = hidden["h"], hidden["g"]
    info["hidden"] = dict(cells=a.size, different=int((a.view("<u4") != b.view("<u4")).sum()),
                          max_abs=float(np.max(np.abs(a.astype(np.float64)-b))))
    traces, observations = {}, {}
    info["prompt"] = {}
    for mode in MODES:
        first, _, marks = prompt(work, mode)
        info["prompt"][mode] = marks
        for cpu in "hg":
            key = mode + cpu
            record = read(work / f"{key}.json")
            ids, hashes = record["tokens"], record["hashes"]
            raw = np.load(work / f"{key}.npy", allow_pickle=False)
            scores = np.stack([r.masked(v, mask[int(j > 0)]) for j, v in enumerate(raw)])
            require(record["prompt"] == marks and first.tobytes() == raw[0].tobytes() and
                    hashes["cross"] == marks["cross"] and hashes["raw"] == fingerprint(raw) and
                    hashes["tokens"] == fingerprint(np.asarray(ids, dtype="<u4")) and
                    hashes["masked"] == r.check_rows(scores, ids), "swapped trajectory drift")
            hashes["hidden"] = fingerprint(hidden[mode[0]])
            words = normalize(tok.decode(ids, skip_special_tokens=True)).split()
            k = "recode" if key == "hhh" else key
            traces[k] = r.Trace(ids, words, raw, hashes)
            observations[k] = dict(tokens=ids, words=words, hashes=hashes)
    for table, key in ((ASR / "evidence", "recode"), (HERE / "guest", "ggg")):
        prior = next(row for row in load(table)[0] if row["uid"] == TARGET)
        require(prior["streams"][0]["hashes"] == observations[key]["hashes"] and
                prior["features"] == fingerprint(x), "same-CPU control changed")
    return dict(uid=TARGET, samples=samples, reference=normalize(text).split(), features=fingerprint(x),
                observed=observations, versus_recode={k: divergence(t, traces["recode"])
                                                      for k, t in traces.items() if k != "recode"})


def main(cache, graphs, out, qemu):
    acquire(cache, True, build_kit=False)
    require(PLAN["anchors"][4] == TARGET and digest(qemu) == GUEST["qemu_sha256"] and
            digest(Path(runtime.__file__)) == GUEST["ort_extension_sha256"], "different QEMU or ORT")
    source = read(ASR / "evidence/result.json")["metadata"]["graphs"]["models"]
    names = [f"{p}.recode.onnx" for p in PARTS]
    require(all(digest(graphs / k) == source[k] for k in names), "wrong U8 graphs")
    subprocess.run(["lake", "--wfail", "build", "qgreedy"], cwd=ROOT, check=True)
    work = out / "checkpoints"
    work.mkdir(parents=True)
    guest = [qemu, "-cpu", "Haswell-v2"]
    probe = work / "cpu"
    subprocess.run(["cc", "-O2", ASR.parent / "mlas/cpu.c", "-o", probe], check=True)
    capabilities = subprocess.check_output([*guest, probe], text=True)
    require(dict(s.split("=") for s in capabilities.split()) == GUEST["cpu"], "guest CPUID changed")
    (_, text, size, x), = corpus(cache, [TARGET])
    np.save(work / "features.npy", x)
    encode(graphs, work, "h")
    cmd = [*guest, sys.executable, Path(__file__).resolve(), "internal", cache, graphs, work]
    subprocess.run([*cmd, "prefill"], check=True)
    prefill(graphs, work, "h")
    subprocess.run([*cmd, "finish"], check=True)
    finish(cache, graphs, work, "h")
    info = dict(guest_sha256=digest(HERE / "guest/result.json"),
                models={k: source[k] for k in names})
    row = compare(cache, work, text, size, x, info)
    stats = save(out / "evidence", [row], info)
    print("encoder differences", info["hidden"])
    for k, m in stats["systems"].items():
        print(k, m["minimum_edits"], "edits", row["versus_recode"].get(k, {}).get("step"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["internal"]:
        cache, graphs, work = map(Path, sys.argv[2:5])
        if sys.argv[5] == "prefill":
            encode(graphs, work, "g")
            prefill(graphs, work, "g")
        else:
            require(sys.argv[5] == "finish", "invalid guest stage")
            finish(cache, graphs, work, "g")
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--cache", type=Path, default=WORK / "assets")
        p.add_argument("--graphs", type=Path, default=WORK / "run")
        p.add_argument("--out", type=Path, default=WORK / "repair/stages")
        p.add_argument("--qemu", default="qemu-x86_64")
        a = p.parse_args()
        main(a.cache.resolve(), a.graphs.resolve(), a.out.resolve(),
             Path(shutil.which(a.qemu) or a.qemu).resolve(strict=True))
