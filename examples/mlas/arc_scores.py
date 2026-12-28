"""Certify ARC answer tokens and measure changes between paired model runs."""

from hashlib import sha256
import json
import subprocess

import numpy as np

from audit import check
from qworker import VOCAB
from verify import HERE

ROOT = HERE.parents[1]
PAIRS = (
    ("stock", "perm"),
    ("stock", "adjacent"),
    ("except", "both"),
    ("stock", "except"),
    ("adjacent", "both"),
    ("both", "perm"),
    ("raw", "sparse"),
    ("optimized-stock", "optimized-perm"),
    ("native-raw", "native-sparse"),
    ("stock", "native-stock"),
    ("perm", "native-perm"),
    ("raw", "native-raw"),
    ("optimized-stock", "optimized-native-stock"),
    ("optimized-perm", "optimized-native-perm"),
    ("stock", "optimized-stock"),
    ("perm", "optimized-perm"),
    ("native-stock", "optimized-native-stock"),
)


def units(score):
    """Independently express a finite binary32 value in units of 2^-149."""
    top, bottom = float(score).as_integer_ratio()
    return top * (2**149 // bottom)


def select(full, codes, widths):
    check(np.isfinite(full).all(), "non-finite ARC scores")
    check(len(codes) == 5 and len(widths) == len(full) and np.all((3 <= widths) & (widths <= 5)),
          "invalid ARC choice count")
    scores = full[:, codes].copy()
    scores[np.arange(5) >= widths[:, None]] = np.finfo(np.float32).min
    answer = scores.argmax(1).astype("<i4")
    check(np.all(answer < widths), "padding won")
    return scores, answer


def rows(path, ids, vocab, count):
    result = json.loads(subprocess.check_output(
        [ROOT / ".lake/build/bin/qgreedy", "--rows", path, ids, str(vocab)], text=True))
    check(result == dict(accepted=True, rows=count, blocks=1, vocab=vocab), "incomplete row check")
    return result


def summarize(out, key, full, questions, codes, widths):
    scores, answer = select(full, codes, widths)
    top = full.argmax(1).astype("<i4")
    choices = out / f"{key}.choices.f32"
    pred = out / f"{key}.pred.i32"
    unrestricted = out / f"{key}.top.i32"
    scores.tofile(choices)
    answer.tofile(pred)
    top.tofile(unrestricted)
    greedy = dict(choices=rows(choices, pred, 5, len(full)),
                  full=rows(out / f"{key}.f32", unrestricted, VOCAB, len(full)))
    stats, items = {}, []
    for i, question in enumerate(questions):
        stat = stats.setdefault(question["split"], dict(rows=0, correct=0))
        stat["rows"] += 1
        stat["correct"] += int(answer[i] == question["gold"])
        valid = scores[i, :widths[i]]
        items.append(dict(sample_id=i, prediction=int(answer[i]), unrestricted=int(top[i]),
                          scores=valid.tolist(), bits=valid.view("<u4").tolist(),
                          last_sha256=sha256(full[i]).hexdigest()))
    print(key, stats, flush=True)
    return dict(greedy=greedy, stats=stats, rows=items, final_logits_sha256=sha256(full).hexdigest(),
                scores_sha256=sha256(scores).hexdigest(), predicted_sha256=sha256(answer).hexdigest(),
                unrestricted_sha256=sha256(top).hexdigest())


def certify(out, results):
    replay = json.loads(subprocess.check_output(
        ["lake", "env", "lean", "-DwarningAsError=true", "--run", HERE / "Choices.lean",
         str(VOCAB), out.resolve(), *results], cwd=ROOT, text=True))
    for result, verified in zip(results.values(), replay, strict=True):
        for item, exact in zip(result["rows"], verified, strict=True):
            check(exact == [item["prediction"], *map(units, item["scores"])],
                  "answer or exact score does not match Lean")
            item["units"] = exact[1:]


def transition(x, y, gold):
    """Compute the two margins using the exact integers returned by Lean."""
    old, new = x["prediction"], y["prediction"]
    check(old != new, "same prediction")
    u, v = x["units"], y["units"]
    before, after = u[old] - u[new], v[new] - v[old]
    check(before >= int(old > new) and after >= int(new > old), "winner did not cross")
    return dict(sample_id=x["sample_id"], old=old, new=new, gold=gold,
                before_units=before, after_units=after, swing_units=before + after)


def compare(questions, full, results):
    pairs = {}
    for a, b in PAIRS:
        if a not in results or b not in results:
            continue
        records = {}
        for i, question in enumerate(questions):
            x, y = results[a]["rows"][i], results[b]["rows"][i]
            changed = np.count_nonzero(full[a][i].view("<u4") != full[b][i].view("<u4"))
            r = records.setdefault(question["split"],
                                   dict(rows=0, full_rows_changed=0, full_words_changed=0,
                                        option_rows_changed=0, option_words_changed=0, top_changed=0,
                                        gained=0, lost=0, flips=[]))
            r["rows"] += 1
            r["full_rows_changed"] += int(changed > 0)
            r["full_words_changed"] += int(changed)
            r["option_rows_changed"] += int(x["bits"] != y["bits"])
            r["option_words_changed"] += sum(u != v for u, v in zip(x["bits"], y["bits"], strict=True))
            r["top_changed"] += int(x["unrestricted"] != y["unrestricted"])
            if x["prediction"] != y["prediction"]:
                r["gained"] += int(y["prediction"] == question["gold"])
                r["lost"] += int(x["prediction"] == question["gold"])
                r["flips"].append(transition(x, y, question["gold"]))
        pairs[f"{a} -> {b}"] = records
    return pairs
