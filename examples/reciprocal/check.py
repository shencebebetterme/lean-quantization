#!/usr/bin/env python3
"""Offline audit of the measured Qwen weight, generation and ARC evidence."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
E = HERE / "evidence"
sys.path.insert(0, str(HERE.parent / "arc"))
import prove


def read(name):
    return json.loads((E / (name + ".json")).read_text())


def check(condition, why):
    if not condition:
        raise ValueError(why)


def compiler():
    ov, ort = read("ov"), read("ort")
    fp = ov["outputs"]
    check(len(ov["tensors"]) == 168 and sum(t["shape"][0]*t["shape"][1] for t in ov["tensors"])
          == ov["elements"] == 357826560, "coverage")
    check(sum(t["half_peaks"] for t in ov["tensors"]) == 1075, "half peaks")
    check(set(ort) == {v+"-"+s for v in ["24", "32"] for s in ["off", "all", "skip"]}, "ORT versions")
    for key, run in dict(ort, ov=ov).items():
        grid = read("grid/"+key)
        check(grid["compiler"] == run["compiler"] and grid["provider"] == run["provider"]
              and (grid["pairs"], grid["fp32_changes"]) == (32512, 7886)
              and len(grid["changes"]) == 4, key)
        check(set(run["outputs"]) == set(fp), "routes")
        for route, result in run["outputs"].items():
            multiply = route == "multiply" or (route.startswith("Reciprocal/") and run["provider"] != "all")
            if key != "ov":
                check(result == fp["multiply" if multiply else "direct"], key+" "+route)
            if "/" in route:
                changed = route != "QuantizeLinear/dynamic" if key == "ov" else multiply
                check(grid["results"][route]["vs_div"] == 4 * int(changed), key+" grid")
    return ov


def table():
    a = re.search(r'TABLE = bytes.fromhex\("([0-9a-f]+)"\)', (HERE/"repair.py").read_text())
    b = re.search(r'table : Nat := (0x[0-9a-f]+)', (HERE/"HalfPeak.lean").read_text())
    value = bytes.fromhex(a[1])
    check(len(value) == 16 and int.from_bytes(value, "little") == int(b[1], 16), "Lean bitset")
    return int(b[1], 16)


def weights(ov, key, expected):
    meta = read(key+".model")
    edits = ov["changes"][meta["weight_sha256"]]
    result = ov["outputs"][meta["method"]]
    files = meta["changed_file_offsets"]
    check(len(edits) == meta["changes"] == result["edits"] == len(files) == expected
          and files == sorted(set(files)) and result["sha256"] == meta["weight_sha256"], key+" edits")
    tensors = {t["name"]: t for t in ov["tensors"]}
    mask = table()
    for e in edits:
        t = tensors[e["name"]]
        k, n = t["shape"]
        peak = t["peak"] >> 16
        value = (64 - ((mask >> (peak & 127)) & 1)) * (-1 if e["bf16"] >> 15 else 1)
        check(0 <= e["input"] < k and 0 <= e["output"] < n and e["scale"] == t["scale"]
              and e["source_offset"] == t["source_offset"]+2*(e["output"]*k+e["input"])
              and (e["bf16"] & 32767) == peak-128 and e["original"] == value
              and abs(value-e["alternate"]) == 1, key+" coordinate")
    check(len({e["source_offset"] for e in edits}) == len(edits), "duplicate edits")
    repair = read("repair")[key]
    check(repair["edits"] == expected and repair["magnitudes"] == {"63": 130, "64": 945}
          and repair["restored_sha256"] == ov["exported"]["sha256"]
          and repair["projections_changed"] == len({e["name"] for e in edits}), "repair")
    return meta["model_sha256"]


def generations(key, base):
    run = read(key+".generations")
    check(len(run["rows"]) == 128 and run["threads"] == 4 and run["budget"] == 16, key+" regime")
    first = changed = 0
    for i, (r, b, g) in enumerate(zip(run["rows"], base, read(key+".greedy"), strict=True)):
        check(g["sample_id"] == r["sample_id"] == i and g["tokens"] == r["tokens"]
              and g["accepted"] and g["vocab"] == 151936 and 1 <= g["rows"] == len(r["tokens"]) <= 16
              and r["prompt_sha256"] == b["prompt_sha256"], key+" generation")
        first += r["tokens"][0] != b["tokens"][0]
        changed += r["tokens"] != b["tokens"]
    return first, changed


def answers(key, runs):
    rows = prove.read(E / (key+".bin"))
    baseline, target = runs["baseline"], runs[key]
    check(len(rows) == 3548 and baseline["prompts_sha256"] == target["prompts_sha256"], "ARC inputs")
    for j, run in enumerate([baseline, target]):
        scores = b"".join(r[4+20*j:24+20*j] for r in rows)
        ids = b"".join(r[2+j].to_bytes(4, "little") for r in rows)
        check(sha256(scores).hexdigest() == run["scores_sha256"]
              and sha256(ids).hexdigest() == run["predicted_sha256"]
              and run["extraction"]["vocabulary_values"] == 539068928 and not run["optimized"]
              and not run["plugin_sha256"] and run["system"] == baseline["system"], "ARC bytes")
    report = read(key+".all")
    proof = report.pop("proof")
    check(proof["exported_bytes_and_positions"] and prove.emit(rows)[1] == report, "proof input")
    return prove.counts(prove.summary(rows))


def main():
    ov = compiler()
    runs = read("answers")
    base = read("baseline.generations")["rows"]
    for key, edits, first, changed, correct, flips in [
        ("baseline", 0, 0, 0, 1200, 0), ("reciprocal", 102, 84, 121, 1131, 1967),
        ("constant", 240, 85, 117, 1205, 1959), ("dynamic", 116, 83, 123, 1183, 1945)
    ]:
        check(weights(ov, key, edits) == runs[key]["model_proto_sha256"], "graph pin")
        check(generations(key, base) == (first, changed), key+" changed sequences")
        if key != "baseline":
            check(answers(key, runs)[:4] == (3548, 1200, correct, flips), key+" answers")
        print(f"{key:10} {edits:3} edits    {changed:3}/128 sequences    {flips:4}/3548 choices changed")


if __name__ == "__main__":
    main()
