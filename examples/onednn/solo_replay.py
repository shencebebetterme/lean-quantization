"""Cross-check the two oneDNN paths against the independent MLAS ARC archive offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

from arc_replay import HERE, require, units

SAMPLES = (3, 10, 14, 21, 24)
MODES = ("avx2", "native")
CONTROLS = ("direct", "adjacent", "perm")
MLAS = HERE.parent / "mlas/direct"
SOURCE = "d66c84a1c2b505e9eeb7b2ebee9fd21946364999b991b05226f32c27be0f81fa"
RECORD = struct.Struct("<16si32s")
LETTERS = "ABCD"


def archive():
    data = (MLAS / "manifest.json").read_bytes()
    require(sha256(data).hexdigest() == SOURCE, "changed MLAS reference")
    return json.loads(data)


def schedule(mode, cases):
    controls = CONTROLS if mode == "avx2" else (*CONTROLS, "recode")
    rows = [(str(i), key) for key in controls for i in SAMPLES]
    for i in SAMPLES:
        rows.extend((str(i), str(r)) for r in [-1, *cases[str(i)]["zeros"]])
    return rows


def decode(raw):
    scores, token, digest = RECORD.unpack(raw)
    bits = list(struct.unpack("<4I", scores))
    values = list(map(units, bits))
    require(0 <= token < 151936, "invalid vocabulary token")
    return dict(bits=bits, answer=max(range(4), key=values.__getitem__), top=token,
                logits_sha256=digest.hex())


def record(gold, left, right):
    return struct.pack("<4B10I", 3, gold, left["answer"], right["answer"],
                       *left["bits"], 0xff7fffff, *right["bits"], 0xff7fffff)


def unpack(data, runs):
    offset = 0
    result = {}
    for mode in MODES:
        items = schedule(mode, runs[mode]["cases"])
        chunk = data[offset:offset+len(items)*RECORD.size]
        require(len(chunk) == len(items)*RECORD.size
                and sha256(chunk).hexdigest() == runs[mode]["records_sha256"], "wrong score records")
        offset += len(chunk)
        tokens = sha256()
        for index, (i, key) in enumerate(items):
            row = decode(chunk[index*RECORD.size:(index+1)*RECORD.size])
            tokens.update(struct.pack("<i", row["top"]))
            result.setdefault(i, {}).setdefault(mode, {})[key] = row
        choices = runs[mode]["vocabulary"]
        require(choices["accepted"] and choices["rows"] == len(items)
                and choices["ids_sha256"] == tokens.hexdigest(), "wrong vocabulary winners")
    require(offset == len(data), "trailing score bytes")
    return result


def analyze(info, data):
    reference = archive()
    require(info["mlas_sha256"] == SOURCE and info["graph"]["guest"] == reference["instrumented"]["guest"]
            and info["swap"]["source_sha256"] == reference["weight_sha256"], "different reference graph")
    runs = info["runs"]
    rows = unpack(data, runs)
    report = {}
    for i, pair in rows.items():
        q = reference["cases"][i]
        positions = sorted(r for group in q["groups"] for r in group)
        z = q["zero"]
        delta = max(0, 134*z-32768)
        require(positions == sorted(set(positions)) and delta in (1000, 1134), "wrong zero row")
        avx, native = pair["avx2"], pair["native"]
        require(avx["direct"] == avx["-1"] and native["direct"] == native["-1"]
                and all(native[k] == native["recode"] for k in CONTROLS)
                and avx["perm"] == native["direct"], "wrong control logits")
        for r in [-1, *positions]:
            key = str(r)
            require(all(q["native"][key][k] == v for k, v in avx[key].items()),
                    "different host raw logits")
        detail = {}
        for mode, entries in pair.items():
            site = runs[mode]["cases"][i]
            require(site["zeros"] == positions and site["z"] == z
                    and site["correction"] == (-delta if mode == "avx2" else delta)
                    and site["zero_row_sha256"] == sha256(bytes([z])*4864).hexdigest(),
                    "wrong zero-row intervention")
            if mode == "avx2":
                require(site["activation_sha256"] == q["activation_sha256"]["guest"]
                        and site["projection_sha256"] == q["guest"]["-1"]["changed_sha256"],
                        "different guest integer tensors")
            base = entries["direct"]
            changes = [entries[str(r)] for r in positions]
            detail[mode] = dict(baseline=LETTERS[base["answer"]],
                                answers="".join(LETTERS[c["answer"]] for c in changes),
                                changed=sum(c["answer"] != base["answer"] for c in changes),
                                tokens_changed=sum(c["top"] != base["top"] for c in changes))
        guest = q["guest"]
        report[i] = dict(id=q["id"], gold=LETTERS[q["gold"]], zeros=positions, offset=delta,
                         guest=LETTERS[guest["-1"]["answer"]], adjacent=LETTERS[avx["adjacent"]["answer"]],
                         perm=LETTERS[avx["perm"]["answer"]],
                         guest_differences=sum(guest[k]["answer"] != avx[k]["answer"] for k in guest),
                         **detail)
    return report


def replay(folder):
    info = json.loads((folder / "solo.json").read_text())
    data = (folder / "solo.bin").read_bytes()
    result = analyze(info, data)
    cases = unpack(data, info["runs"])
    digest = sha256()
    for mode in MODES:
        for i in SAMPLES:
            key = str(i)
            gold = LETTERS.index(result[key]["gold"])
            entries = cases[key][mode]
            for r in result[key]["zeros"]:
                digest.update(record(gold, entries["-1"], entries[str(r)]))
    require(digest.hexdigest() == info["choices"]["records_sha256"], "wrong paired decisions")
    require(result == info["results"], "wrong zero-row outcome summary")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "evidence")
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
