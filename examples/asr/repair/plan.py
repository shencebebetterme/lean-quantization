"""Freeze the model, exploratory anchors and unseen utterance IDs before searching for repairs."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ASR = HERE.parent
sys.path.insert(1, str(ASR))

from evidence import digest, dump, load, read, require


def choose_anchors():
    rows, _ = load(ASR / "evidence")
    pool = []
    for r in rows:
        recoded = r["streams"][0]
        direct = r["streams"][r["route"]["dnnl"]]
        if (len(r["reference"]) >= 8 and r["reference"] == recoded["words"] and
                r["reference"] != direct["words"]):
            pool.append((len(recoded["tokens"]), r["uid"]))
    selected, speakers = [], set()
    for _, uid in sorted(pool):
        speaker = uid.split("-")[0]
        if speaker not in speakers:
            speakers.add(speaker)
            selected.append(uid)
        if len(selected) == 6:
            break
    require(len(selected) == 6, "incomplete development set")
    return selected, [r["uid"] for r in rows]


def choose_holdout(cache, previous):
    """Read only IDs and FLAC headers. No transcripts, features or model queries."""
    import io
    import pyarrow.parquet as pq
    import soundfile as sf
    from common import DATA, PINS, rank

    file = cache / DATA
    require(digest(file) == PINS[DATA]["sha256"], "different LibriSpeech archive")
    seen, eligible, order = set(previous), defaultdict(list), []
    for batch in pq.ParquetFile(file).iter_batches(
            batch_size=16, columns=["id", "speaker_id", "audio"], use_threads=False):
        for r in batch.to_pylist():
            uid = r["id"]
            require(str(r["speaker_id"]) == uid.split("-")[0], "invalid metadata")
            order.append(uid)
            if uid in seen:
                continue
            info = sf.info(io.BytesIO(r["audio"]["bytes"]))
            require(info.channels == 1 and info.samplerate == 16000 and info.format == "FLAC",
                    "unsupported speech header")
            if 0 < info.frames <= 480000:
                eligible[r["speaker_id"]].append(uid)
    keep = {u for options in eligible.values() for u in sorted(options, key=rank)[:4]}
    require(len(set(order)) == len(order) == 2620 and len(eligible) == 40 and
            len(keep) == 160 and not keep & seen, "invalid held-out cohort")
    return [uid for uid in order if uid in keep]


def catalogue(out):
    import onnx
    from onnx.numpy_helper import to_array

    meta = read(ASR / "evidence/result.json")["metadata"]["graphs"]["models"]
    groups = defaultdict(list)
    for part in ("encoder", "decoder", "decoder_with_past"):
        path = out / f"{part}.signed.onnx"
        require(digest(path) == meta[path.name], "signed graph version changed")
        m = onnx.load(path)
        init = {v.name: v for v in m.graph.initializer}
        users = [v for n in m.graph.node for v in n.input]
        for i, node in enumerate(m.graph.node):
            if node.op_type != "MatMulInteger":
                continue
            x, w, z, bz = node.input
            require(not node.domain and users.count(w) == users.count(bz) == 1 and
                    x and z and node.name, "expected private weight and zero-point inputs")
            b, zero = to_array(init[w]), to_array(init[bz])
            k, n = b.shape
            require(b.dtype.name == zero.dtype.name == "int8" and zero.shape == (n,)
                    and not zero.any(), "unsupported byte layout")
            payload = b.tobytes()+zero.tobytes()
            groups[node.name].append(dict(part=part, index=i, k=k, n=n,
                                          sha256=sha256(payload).hexdigest(), size=len(payload)))
    result = []
    for name, sites in sorted(groups.items()):
        require(len({(s["k"], s["n"], s["sha256"]) for s in sites}) == 1 and
                len({s["part"] for s in sites}) == len(sites), "inconsistent projection copies")
        result.append(dict(id=len(result), name=name, sites=sites,
                           bytes=sum(s["size"] for s in sites)))
    require(len(result) == 64 and sum(len(r["sites"]) for r in result) == 96, "wrong search domain")
    return result


def manifest(cache, out):
    anchors, previous = choose_anchors()
    return dict(anchors=anchors, held_out=choose_holdout(cache, previous),
                catalogue=catalogue(out), source_sha256=digest(ASR / "evidence/utterances.jsonl"))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--write", type=Path, help="optional fresh manifest path")
    args = p.parse_args()
    frozen = manifest(args.cache, args.out)
    if args.write:
        require(not args.write.exists(), "choose a new manifest path")
        dump(args.write, frozen)
    else:
        require(frozen == read(HERE / "plan.json"), "reconstructed plan differs")
    print(len(frozen["catalogue"]), "projections,", len(frozen["held_out"]), "held out")
    print("exploratory anchors", *frozen["anchors"])
