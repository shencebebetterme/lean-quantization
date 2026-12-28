"""Compare complete i32 readouts, recover observed counts, and pack the affected columns."""
from collections import Counter
import json
import struct

import numpy as np

from make import WIDTH, file_hash, validate, write_json


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def counts(frame):
    """No weights needed. Widen before multiplying by -2."""
    residues = (-2*frame.astype("<i8")) % 255
    hits = residues[2:].sum(axis=0)
    validate(not residues[0].any(), "anchor row should have no clips")
    validate(np.array_equal(hits % 255, residues[1]), "zero row and tiled counts disagree")
    return hits


def contract(cases, path):
    lines = path.read_text(encoding="utf-8").splitlines()
    ops = [s.split(",") for s in lines if ",primitive,exec,cpu,matmul," in s]
    implementations = Counter(r[6] for r in ops)
    expected = Counter(f"{r['rows']}x{r['k']}:{r['k']}x{r['n']}" for r in cases)
    validate(Counter(r[-2] for r in ops) == expected and
             all("src:u8:" in r[8] and "wei:s8:" in r[8] and "dst:s32:" in r[8] for r in ops),
             "missing or unexpected oneDNN primitive")
    validate(any("cpu,isa:Intel AVX2" in s for s in lines), "expected oneDNN AVX2")
    return dict(implementation=dict(implementations), calls=len(ops),
                version=next(s.split("info,")[1] for s in lines if ",info,oneDNN v" in s))


def records(cases, path, incidents):
    """Store all rows for every affected column, in order, with signed i32 words."""
    frame = np.fromfile(path, dtype="<i4")
    expected = Counter((i,j) for i,j,*_ in incidents)
    seen = {}
    worst = None
    pos = nonzero = blind = 0
    excerpt = bytearray()
    for c in cases:
        i, rows, n = c["node"], c["rows"], c["n"]
        validate(rows == 2+(c["k"]+WIDTH-1)//WIDTH, "incorrect probe dimensions")
        y = frame[pos:pos+rows*n].reshape(rows,n)
        pos += rows*n
        hits = counts(y)
        nonzero += int(np.count_nonzero(y[1]))
        validate(not np.any((hits == 0) & (y[1] != 0)), "unexplained nonzero response")
        for j in np.flatnonzero(hits).tolist():
            col = y[:,j].tolist()
            total = int(hits[j])
            seen[i,j] = total
            blind += int(col[1] == 0)
            if worst is None or abs(worst["zero"]) < abs(col[1]):
                worst = dict(node=i, column=j, zero=col[1], clips=total)
            excerpt.extend(struct.pack("<IIBH", i, j, rows, total))
            excerpt.extend(y[:,j].tobytes())
    validate(pos == len(frame) and seen == expected, "mismatch with static pair counts")
    return dict(active_columns=len(seen), active_projections=len({i for i,_ in seen}),
                zero_failures=nonzero, cancelled=blind, clips=sum(seen.values()),
                max_per_column=max(seen.values(),default=0), max_zero=worst), bytes(excerpt)

def summarize(root, runs):
    manifest = load(root/"manifest.json")
    for name, digest in manifest["files"].items():
        validate(file_hash(root/name) == digest, f"input changed: {name}")
    refs = {m: file_hash(root/(m+".i32")) for m in ["wide","paired"]}
    cases = manifest["cases"]
    positions = sum(c["rows"]*c["n"] for c in cases)
    for mode in refs:
        validate((root/(mode+".i32")).stat().st_size == positions*4, "bad prediction length")
    results, excerpt, cached = {}, None, {}
    for name in runs:
        f = root/(name+".i32")
        digest = file_hash(f)
        matches = [key for key, ref in refs.items() if ref == digest]
        validate(matches, f"{name} matches neither arithmetic contract. Inspect {f}")
        if digest not in cached:
            events = load(root/"incidents.json") if "paired" in matches else []
            data, packed = records(cases, f, events)
            cached[digest] = data
            if "paired" in matches:
                excerpt = packed
        run = dict(sha256=digest, matches=matches)
        if name == "dnnl":
            run["oneDNN"] = contract(cases, root/"dnnl.log")
        results[name] = run
    if excerpt is not None:
        (root/"observed.bin").write_bytes(excerpt)
    result = dict(sources=manifest["sources"], inputs=manifest["files"], runs=results,
                  projections=len(cases), weights=sum(c["k"]*c["n"] for c in cases),
                  columns=sum(c["n"] for c in cases), values=positions,
                  widths=dict(Counter(str(c["k"]) for c in cases)),
                  physical_signed=sum(c["signed"] for c in cases),
                  physical_unsafe=sum(c["events"] for c in cases),
                  manifest=file_hash(root/"manifest.json"), predicted=refs, recovered=cached,
                  observed=file_hash(root/"observed.bin") if excerpt is not None else None)
    write_json(root/"report.json", result)
    return result
