"""Independently replay Qwen3 ARC answer and vocabulary transitions with Python's standard library."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "arc/evidence"
ROWS = 3548
CUT = 1172
CODES = (362, 425, 356, 422, 468)
CHANGE = {(True, True): "both", (False, False): "neither",
          (True, False): "answer_only", (False, True): "vocabulary_only"}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def units(word):
    """Decode one finite binary32 word in units of 2^-149 with integer arithmetic."""
    exponent = word >> 23 & 255
    require(exponent != 255, "nonfinite answer score")
    fraction = word & 0x7fffff
    magnitude = (0x800000 + fraction) << (exponent - 1) if exponent else fraction
    return -magnitude if word >> 31 else magnitude


def summarize(records, tokens):
    n = len(records)
    changes = dict(both=0, answer_only=0, vocabulary_only=0, neither=0)
    scope = {k: dict(agreed=0, outside=0, earlier_tie=0) for k in ("folded", "direct")}
    totals = dict(rows=n, recode=0, raw=0, changed=0, lost=0, gained=0, switched=0)
    for row, pair in zip(records, tokens, strict=True):
        width, gold, left, right = row[:4]
        width += 1
        require(3 <= width <= 5 and gold < width, "invalid width or gold label")
        for i, name in enumerate(scope):
            token = pair[i]
            require(0 <= token < 151936, "token outside vocabulary")
            values = struct.unpack_from("<5I", row, 4+20*i)
            require(all(word == 0xff7fffff for word in values[width:]), "invalid score padding")
            scores = [units(v) for v in values[:width]]
            chosen = max(range(width), key=scores.__getitem__)
            require(chosen == row[2+i], "wrong first answer maximum")
            if token == CODES[chosen]:
                scope[name]["agreed"] += 1
            elif token not in CODES[:width]:
                scope[name]["outside"] += 1
            else:
                j = CODES.index(token)
                require(chosen < j and token < CODES[chosen] and scores[chosen] == scores[j],
                        "a legal but different vocabulary winner requires a reversed tie")
                scope[name]["earlier_tie"] += 1
        answer, vocab = left != right, pair[0] != pair[1]
        changes[CHANGE[answer, vocab]] += 1
        totals["recode"] += left == gold
        totals["raw"] += right == gold
        if answer:
            totals["changed"] += 1
            totals["lost" if left == gold else "gained" if right == gold else "switched"] += 1
    return dict(rows=n, **scope, changes=changes), totals


def checksums(records, tokens, side):
    scores, winners, ids = bytearray(), bytearray(), bytearray()
    decoded = []
    for row, pair in zip(records, tokens, strict=True):
        width, winner = row[0]+1, row[2+side]
        raw = row[4+20*side:24+20*side]
        scores.extend(raw)
        winners.extend(struct.pack("<i", winner))
        ids.extend(struct.pack("<i", pair[side]))
        decoded.append([winner, *map(units, struct.unpack("<5I", raw)[:width])])
    exact = json.dumps(decoded, separators=(",", ":")).encode("ascii")
    return (sha256(scores).hexdigest(), sha256(winners).hexdigest(),
            sha256(ids).hexdigest(), sha256(exact).hexdigest())


def controls(run, records):
    """Check the report's run identities, dispatch volumes and within-level comparisons."""
    if "verification_sources_sha256" in run:
        files = {"examples/arc/evaluate.py", "examples/avx2/workload.py", "examples/mlas/Choices.lean",
                 "examples/onednn/arc_capture.py", "examples/onednn/kernel.hpp", "examples/onednn/q3arc.py"}
        for key in ("capture_sources_sha256", "verification_sources_sha256"):
            stamp = run[key]
            if key.startswith("capture_") and stamp is None:
                continue
            require(isinstance(stamp, dict) and stamp.keys() == files
                    and all(isinstance(d, str) and len(d) == 64 and all(c in "0123456789abcdef" for c in d)
                            for d in stamp.values()), "malformed protocol source hashes")
    paths, n = run["runs"], len(records)
    groups = {"dnnl": "plain-stock", "ort": "ort-stock"}
    comparable = ("final_logits_sha256", "scores_sha256", "predicted_sha256", "vocabulary",
                  "extraction", "splits", "vs_recode")
    repairs = {}
    for prefix, base in groups.items():
        for path in (prefix + "-explicit", prefix + "-folded"):
            require(all(paths[path][k] == paths[base][k] for k in comparable), "different repair summary")
            repairs[path] = dict(reference=base, rows=0, words=0)
    require(run["within_level"] == repairs and set(paths) == {*repairs, *groups.values(), "dnnl-direct"},
            "wrong control paths")
    same = paths["plain-stock"]["final_logits_sha256"] == paths["ort-stock"]["final_logits_sha256"]
    require(same == (run["stock_between_levels"]["words"] == 0), "wrong baseline comparison")
    width = bytes(row[0]+1 for row in records)
    traces = set()
    for name, blob in paths.items():
        v, extract = blob["vocabulary"], blob["extraction"]
        require(blob["optimized"] == name.startswith("ort-") and v["accepted"] and v["vocab"] == 151936
                and v["rows"] == extract["rows"] == n and extract["vocabulary_values"] == n*151936
                and extract["selected"] == sum(width) and extract["widths_sha256"] == sha256(width).hexdigest(),
                "wrong answer counts or optimization")
        if name.startswith("dnnl-"):
            d = blob["dispatch"]
            require((d["isa"], d["implementation"], d["oneDNN"]) == ("AVX2", "gemm:jit", "3.15.0")
                    and d["calls"] == n*196 == sum(d["by_weight"].values()), "wrong JIT profile")
            traces.add(d["descriptors_sha256"])
    require((len(traces) == 1) == run["same_primitive_sequence"], "wrong dispatch sequence comparison")


def replay(folder):
    run = json.loads((folder / "q3arc.json").read_text())
    full = (ARCHIVE / "q3.bin").read_bytes()
    proof = json.loads((ARCHIVE / "proofs.json").read_text())["q3"]
    require(len(full) == 44*ROWS and sha256(full).hexdigest() == run["arc_records_sha256"]
            == proof["all"]["records_sha256"], "wrong ARC records")
    n = run["requests"]
    require(n == ROWS or (0 < n <= 2*CUT and n%2 == 0), "invalid per-split prefix")
    cut = CUT if n == ROWS else n//2
    data = full[:44*cut] + full[44*CUT:44*(CUT+n-cut)]
    require(sha256(data).hexdigest() == run["selected_records_sha256"]
            and tuple(run["answer_ids"]) == CODES and run["vocab"] == 151936
            and run["split_order"] == ["ARC-Challenge", "ARC-Easy"], "wrong question or answer order")
    records = [data[i:i+44] for i in range(0, len(data), 44)]
    controls(run, records)
    raw = (folder / "q3tokens.i32").read_bytes()
    require(len(raw) == n*8 and sha256(raw).hexdigest() == run["choice_scope"]["tokens_sha256"],
            "wrong generated token pairs")
    tokens = list(struct.iter_unpack("<ii", raw))
    result = {}
    for key, a, b in (("challenge", 0, cut), ("easy", cut, n), ("all", 0, n)):
        scope, totals = summarize(records[a:b], tokens[a:b])
        require(scope == run["choice_scope"][key] and totals == run["direct_control"]["transitions"][key],
                f"wrong transition counts for {key}")
        if n == ROWS:
            require(totals == proof[key]["totals"], f"wrong ARC proof for {key}")
        free = scope["changes"]["both"] + scope["changes"]["vocabulary_only"]
        result[key] = dict(forced=totals["changed"], unrestricted=free, **scope["changes"])
    for side, key in enumerate(("dnnl-folded", "dnnl-direct")):
        blob = run["runs"][key]
        want = (blob["scores_sha256"], blob["predicted_sha256"],
                blob["vocabulary"]["ids_sha256"], blob["extraction"]["units_sha256"])
        require(checksums(records, tokens, side) == want, f"incorrect {key} score or token digest")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "evidence",
                        help="folder with q3arc.json and q3tokens.i32")
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
