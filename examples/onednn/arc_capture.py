"""Small streaming checks shared by the full ARC replay and network-free tests."""

from collections import Counter
from hashlib import sha256

import numpy as np

from check import require

GROUPS = (("ort-stock", "ort-explicit", "ort-folded"),
          ("plain-stock", "dnnl-explicit", "dnnl-folded"))
DIRECT = "dnnl-direct"
NAMES = (*GROUPS[0], *GROUPS[1], DIRECT)
KERNEL = ("onednn_verbose,v1,primitive,exec,cpu,matmul,gemm:jit,undef,"
          "src:u8::blocked:ab::f0 wei:s8::blocked:ab::f0 dst:s32::blocked:ab::f0,"
          "attr-scratchpad:user attr-zero-points:src0:0:s32,,")
BUILD = {"onednn_verbose,v1,info,oneDNN v3.15.0 (commit N/A)",
         "onednn_verbose,v1,info,cpu,runtime:sequential,nthr:1",
         "onednn_verbose,v1,info,cpu,isa:Intel AVX2"}


def dispatch(lines, lengths, matrices):
    """Check every question's U8×S8 primitive descriptors, including its actual M."""
    header = set()
    expected = {m: {f"{m}x{k}:{k}x{n}": count for (k, n), count in matrices.items()}
                for m in set(lengths)}
    per_question = sum(matrices.values())
    calls = 0
    seen = Counter()
    transcript = sha256()
    for line in lines:
        line = line.rstrip()
        if line in BUILD:
            header.add(line)
        if ",primitive,exec," not in line:
            continue
        require(header == BUILD and line.startswith(KERNEL), "unexpected oneDNN build or primitive")
        shape, sep, _ = line[len(KERNEL):].partition(",")
        i, j = divmod(calls, per_question)
        require(sep and i < len(lengths), "extra or malformed oneDNN execution")
        seen[shape] += 1
        transcript.update((KERNEL + shape + "\n").encode("ascii"))
        if j == per_question - 1:
            require(seen == expected[lengths[i]], f"unexpected oneDNN executions at question {i}")
            seen.clear()
        calls += 1
    require(calls == len(lengths)*per_question and calls, "missing oneDNN execution")
    return dict(implementation="gemm:jit", isa="AVX2", oneDNN="3.15.0", calls=calls,
                descriptors_sha256=transcript.hexdigest(),
                by_weight={f"{k}x{n}": len(lengths)*n_calls for (k, n), n_calls in matrices.items()})


def words(path, rows, vocab):
    """Return a read-only view, rejecting truncated buffers and trailing bytes."""
    require(path.stat().st_size == 4*rows*vocab, f"wrong file size for {path.name}")
    return np.memmap(path, "<u4", "r", shape=(rows, vocab))


def differences(a, b):
    """Compare all IEEE 754 words in bounded chunks, including the sign of zero."""
    require(a.shape == b.shape and a.ndim == 2 and a.dtype == b.dtype == "<u4", "wrong layout")
    rows = values = 0
    for i in range(0, len(a), 32):
        left, right = a[i:i+32], b[i:i+32]
        require(np.isfinite(left.view("<f4")).all() and np.isfinite(right.view("<f4")).all(),
                "non-finite logits")
        diff = left != right
        values += int(np.count_nonzero(diff))
        rows += int(np.count_nonzero(diff.any(axis=1)))
    return dict(rows=rows, words=values)


def recode(data, questions, winners, scores):
    """Bind the first half of each paired ARC certificate to our extracted words."""
    n = len(questions)
    require(len(data) == n*44 and winners.shape == (n,) and scores.shape == (n, 5)
            and scores.dtype == "<f4", "wrong ARC record layout")
    records = np.frombuffer(data, "u1").reshape(n, 44)
    require(np.array_equal(records[:, :2], [[width-1, gold] for _, _, width, gold, _ in questions]),
            "wrong ARC question order, widths or labels")
    changed = records[:, 4:24].copy().view("<u4") != scores.view("<u4")
    return dict(changed_scores=int(np.count_nonzero(changed)),
                changed_winners=int(np.count_nonzero(records[:, 2] != winners)))


def choice_scope(data, tokens, codes, vocab):
    """Distinguish a vocabulary argmax from the maximum among allowed answers."""
    codes = np.asarray(codes)
    n = len(tokens)
    require(n and len(data) == n*44 and tokens.shape == (n, 2) and tokens.dtype == "<i4"
            and np.all((tokens >= 0) & (tokens < vocab)), "invalid vocabulary IDs")
    require(codes.shape == (5,) and len(set(codes)) == 5 and np.all((codes >= 0) & (codes < vocab)),
            "invalid answer codes")
    records = np.frombuffer(data, "u1").reshape(n, 44)
    width, forced = records[:, 0] + 1, records[:, 2:4]
    scores = records[:, 4:].copy().view("<f4").reshape(n, 2, 5)
    require(np.all((width >= 3) & (width <= 5)) and np.all(forced < width[:, None])
            and np.isfinite(scores).all() and np.array_equal(np.argmax(scores, axis=2), forced),
            "wrong answer predictions")
    legal = (codes == tokens[:, :, None]) & (np.arange(5) < width[:, None, None])
    outside = ~legal.any(axis=2)
    agreed = codes[forced] == tokens
    reversed_tie = ~outside & ~agreed
    for i, j in zip(*np.nonzero(reversed_tie), strict=True):
        choice = forced[i, j]
        winner = int(np.argmax(legal[i, j]))
        require(choice < winner and codes[winner] < codes[choice]
                and scores[i, j, choice] == scores[i, j, winner], "inconsistent tie orders")
    answer, token = forced[:, 0] != forced[:, 1], tokens[:, 0] != tokens[:, 1]
    require(not np.any(agreed.all(axis=1) & (answer != token)), "inconsistent transitions")
    changes = dict(both=int((answer & token).sum()), neither=int((~answer & ~token).sum()),
                   answer_only=int((answer & ~token).sum()), vocabulary_only=int((~answer & token).sum()))
    separate = {name: dict(outside=int(outside[:, i].sum()), earlier_tie=int(reversed_tie[:, i].sum()),
                           agreed=int(agreed[:, i].sum())) for i, name in enumerate(("folded", "direct"))}
    return dict(rows=n, changes=changes, **separate)


def projection(a, z, b, output):
    """Explain each observed int32 dot from the operands that actually reached this site."""
    require(a.ndim == b.ndim == 2 and a.dtype == np.uint8 and b.dtype == np.int8
            and isinstance(z, (int, np.integer)) and 0 <= z <= 255 and output.dtype == np.int32, "wrong projection types")
    m, k = a.shape
    n = b.shape[1]
    require(b.shape[0] == k and min(m, n, k) > 0 and k % 2 == 0 and 2*k*255*128 < 2**31
            and output.shape == (m, n), "unsupported projection dimensions")
    # Every centered product has magnitude at most 255*128. No signed overflow occurs.
    # The same absolute bound on accumulated clipping error also protects exact + diff.
    exact = np.einsum("ik,jk->ij", a.astype("<i4")-int(z), np.ascontiguousarray(b.T, "<i4"),
                      dtype="<i4", optimize=False)
    slots, cols = np.nonzero(np.abs(b[::2].astype("<i2") + b[1::2]) > 128)
    pos = 2*slots
    raw = a[:, pos].astype("<i4") * b[pos, cols] + a[:, pos+1].astype("<i4") * b[pos+1, cols]
    errors = np.clip(raw, -32768, 32767) - raw
    rows, locations = np.nonzero(errors)
    diff = np.zeros_like(output)
    np.add.at(diff, (rows, cols[locations]), errors[rows, locations])
    require(np.array_equal(output, exact + diff), "oneDNN discrepancy outside adjacent-pair clipping")
    stats = dict(cells=output.size, potential=len(slots), clipped=len(rows),
                 changed=int(np.count_nonzero(diff)), peak=int(np.abs(diff).max()))
    if not stats["changed"]:
        return stats, None
    index = np.flatnonzero(diff[rows, cols[locations]])[0]
    r, slot = int(rows[index]), int(locations[index])
    j, p = int(cols[slot]), int(pos[slot])
    return stats, dict(m=m, k=k, n=n, row=r, column=j, start=p, z=int(z),
                       a=a[r, p:p+2].tolist(), b=b[p:p+2, j].tolist(), raw=int(raw[r, slot]),
                       clipped=int(raw[r, slot]+errors[r, slot]), exact=int(exact[r, j]),
                       observed=int(output[r, j]), activation_sha256=sha256(a[r]).hexdigest(),
                       weight_sha256=sha256(b[:, j].tobytes()).hexdigest())
