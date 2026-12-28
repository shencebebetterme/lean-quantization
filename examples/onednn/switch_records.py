"""Replay Qwen3 single-cell interventions using the compact scores and Python's standard library."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

from arc_replay import ARCHIVE, HERE, require, units

RECORD = struct.Struct("<4H2i16si")
SHAPES = ((1024, 2048), (1024, 1024), (1024, 1024), (2048, 1024),
          (1024, 3072), (1024, 3072), (3072, 1024))
SAMPLES = (3102, 3103)


def winner(scores):
    values = [units(w) for w in struct.unpack("<4I", scores)]
    return max(range(4), key=values.__getitem__)


def radius(scores):
    """Largest uniform integer radius preserving the first maximum, in units of 2⁻¹⁴⁹."""
    values = [units(w) for w in struct.unpack("<4I", scores)]
    w = winner(scores)
    return min((values[w]-v-int(j < w))//2 for j, v in enumerate(values) if j != w)


def analyze(data, base, token, length):
    """Validate each candidate and recover first-index decisions from binary32 words."""
    require(0 <= base < 4 and 0 <= token < 151936 and length > 0, "invalid baseline")
    require(data and len(data) % RECORD.size == 0, "truncated intervention records")
    choices, by_site = [0]*4, {}
    single = switched = switched_single = free = both = 0
    previous = None
    first = None
    for idx, row in enumerate(RECORD.iter_unpack(data)):
        i, r, j, count, exact, paired, scores, prediction = row
        point = (i, r, j)
        require(previous is None or previous < point, "repeated or unordered intervention")
        previous = point
        k, n = SHAPES[i % 7]
        require(i < 196 and r < length and j < n and 0 < count <= k//2, "invalid coordinates")
        require(0 < abs(exact-paired) <= count*32512 and abs(exact) <= k*255*128
                and 0 <= prediction < 151936, "invalid cell delta")
        answer = winner(scores)
        changed = answer != base
        choices[answer] += 1
        site = by_site.setdefault(str(i), dict(cells=0, changed=0))
        site["cells"] += 1
        site["changed"] += changed
        single += count == 1
        switched += changed
        switched_single += changed and count == 1
        free += token != prediction
        both += changed and token != prediction
        if first is None and changed and count == 1:
            first = idx
    return dict(cells=sum(choices), changed=switched, one_pair=single, changed_one_pair=switched_single,
                changed_token=free, changed_both=both, answers=choices, first=first, by_site=by_site)


def replay(folder):
    info = json.loads((folder / "q3switch.json").read_text())
    data = (folder / "q3switch.bin").read_bytes()
    require(sha256(data).hexdigest() == info["records_sha256"], "unexpected trial archive")
    source = (ARCHIVE / "q3.bin").read_bytes()
    require(sha256(source).hexdigest() == info["arc_records_sha256"], "unexpected ARC records")
    source_dots = json.loads((folder / "q3dots.json").read_text())
    report = {}
    pos = 0
    for sample in SAMPLES:
        row = source[44*sample:44*(sample+1)]
        require(row[:2] == bytes([3, 1]), "unexpected ARC width or label")
        for direct, name in enumerate(("dnnl-folded", "dnnl-direct")):
            key = f"{sample}-{direct}"
            run = info["sweeps"][key]
            ref = source_dots["runs"][name][str(sample)]
            baseline = row[2+direct]
            original = row[4+20*direct:20+20*direct]
            require(winner(original) == baseline, "wrong recorded baseline choice")
            require(run["baseline"] == ref["final_logits_sha256"] and run["answer"] == ref["answer"]
                    == baseline and run["length"] == ref["length"], "wrong baseline")
            n = run["stats"]["cells"]
            table = data[pos:pos+n*RECORD.size]
            pos += n*RECORD.size
            stats = analyze(table, baseline, ref["unrestricted"], ref["length"])
            require(stats == run["stats"] and sha256(table).hexdigest() == run["records_sha256"],
                    "wrong intervention totals")
            if direct:
                require(ref["changed"] == n, "incomplete direct cell scan")
            selected = run["witness"]
            if stats["first"] is not None:
                index = stats["first"]
                i, r, j, c, exact, paired, scores, _ = RECORD.unpack_from(table, RECORD.size*index)
                require([selected[k] for k in ("index", "site", "row", "column", "clips", "exact", "observed",
                                               "scores", "answer")]
                        == [index, i, r, j, c, exact, paired, scores.hex(), winner(scores)], "wrong witness")
                k, width = SHAPES[i % 7]
                require((selected["m"], selected["k"], selected["n"]) == (ref["length"], k, width)
                        and 0 <= selected["start"] < k and selected["start"] % 2 == 0
                        and len(selected["a"]) == len(selected["b"]) == 2
                        and all(0 <= x < 256 for x in [selected["z"], *selected["a"]])
                        and all(-128 <= b <= 127 for b in selected["b"]), "invalid witness operands")
                require(int(selected["radius_units"]) == min(radius(original), radius(scores)),
                        "wrong first-maximum radius")
                raw = sum(a*b for a, b in zip(selected["a"], selected["b"], strict=True))
                clipped = min(32767, max(-32768, raw))
                require(raw == selected["raw"] and clipped == selected["clipped"]
                        and clipped-raw == paired-exact, "wrong one-pair arithmetic")
            else:
                require(selected is None, "unexpected witness")
            report[key] = {k: stats[k] for k in ("cells", "changed", "one_pair", "changed_one_pair", "answers")}
    require(pos == len(data), "extra intervention records")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "evidence")
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
