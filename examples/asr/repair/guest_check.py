"""Link the emulated ORT evidence to the development inputs and frozen captures."""
from plan import ASR, HERE, load, read, require
from locked import DECISION, frozen
from policy import PLAN
from cert import signature
from evidence import HASHES, distance, score_with_jiwer, sha
from pathlib import Path
import argparse


def compare(directory):
    frozen()
    rows, stats = load(directory)
    meta = read(directory / "result.json")["metadata"]
    require(meta["decision"] == DECISION and meta["guest"] == "Haswell-v2" and
            meta["ort"] == "1.24.4" and "2d924974ef" in meta["build"] and
            sha(meta["qemu_sha256"]) and sha(meta["ort_extension_sha256"]) and
            meta["cpu"] == dict(avx2="1", fma="1", xcr0="0x7", avx512f="0", avx512vnni="0",
                                avxvnni="0", avxvnniint8="0", amxtile="0") and
            meta["fragments"] == dict(signed=["U8S8"], repair=["U8S8", "U8U8"], recode=["U8U8"]),
            "wrong CPU, ORT build or translation inventory")
    search, mixed = read(HERE / "decision/search.json"), read(HERE / "mixed.json")
    prior = {r["uid"]: r for r in load(ASR / "evidence")[0]}
    require([r["uid"] for r in rows] == PLAN["anchors"] and set(mixed) == set(PLAN["anchors"]) and
            set(stats["systems"]) == {"signed", "repair", "recode"}, "wrong guest cases")
    equal = {k: {field: 0 for field in sorted(HASHES)} for k in stats["systems"]}
    print("anchor                   signed   repair   recode  (minimum edits)")
    for i, r in enumerate(rows):
        uid = r["uid"]
        base = prior[uid]
        hashes = mixed[uid]
        require(all(base[k] == r[k] for k in ("uid", "samples", "reference", "features")) and
                set(hashes) == HASHES and all(sha(v) for v in hashes.values()) and
                signature(hashes) == search["trials"][-1]["traces"][i]["capture"],
                "guest inputs or host captures changed")
        host = dict(recode=base["streams"][0]["hashes"], repair=hashes,
                    signed=base["streams"][base["route"]["dnnl"]]["hashes"])
        errors = []
        for key in ("signed", "repair", "recode"):
            t = r["streams"][r["route"][key]]
            errors.append(distance(r["reference"], t["words"]))
            for field in HASHES:
                equal[key][field] += host[key][field] == t["hashes"][field]
        print(f"{uid:21}", " ".join(f"{n:8}" for n in errors))
    print("Matching guest/host hashes", equal)
    return rows, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--guest", type=Path, default=HERE / "guest")
    p.add_argument("--jiwer", action="store_true")
    a = p.parse_args()
    result = compare(a.guest)
    if a.jiwer:
        score_with_jiwer(*result)
        print("all three guest systems matched JiWER")
