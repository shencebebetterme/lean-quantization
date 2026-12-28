#!/usr/bin/env python3
"""Check the reported subset minimum, every answer byte and the two-row Lean witness."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import prove

HERE = Path(__file__).resolve().parent
OPTIONS = ("SimplifiedLayerNormFusion", "MatMulScaleFusion", "DivMulFusion")
NAMES = ("on", "norm", "scale", "norm-scale", "div", "norm-div", "scale-div", "norm-scale-div")
IDS = (616, 3473)


def require(test, why):
    if not test:
        raise ValueError(why)


def load(folder, check_proofs=True, witness=True):
    data = json.loads((folder / "policies.json").read_text())
    runs = data["runs"]
    base = runs["stock-off"]
    require(data["limit"] is None and not base["optimized"] and base["requests"] == 3548, "incomplete run")
    require(data["corpus"] == json.loads((HERE / "corpus.json").read_text()), "corpus mismatch")
    require(len(set(data["scalar_divisions"])) == 49, "unexpected Div inventory")
    tables = {}
    for name, record in runs.items():
        pair = record["paired"]
        key = pair["key"]
        require(key in runs and "/" not in key and "\\" not in key, "invalid capture key")
        if key not in tables:
            rows = prove.read(folder / f"{key}.bin")
            require(len(rows) == 3548, "incomplete candidate scores")
            tables[key] = rows
        rows = tables[key]
        require(sha256(b"".join(rows)).hexdigest() == pair["sha256"], name + " paired digest")
        for f in ("threads", "tokens", "prompts_sha256", "answer_ids", "tokenizer_sha256", "system", "vocab"):
            require(record[f] == base[f], name + " mixed setting " + f)
        for offset, info in ((2, base), (3, record)):
            raw = b"".join(row[4+20*(offset-2):24+20*(offset-2)] for row in rows)
            require(sha256(raw).hexdigest() == info["scores_sha256"], name + " score bytes")
            ids = b"".join(row[offset].to_bytes(4, "little") for row in rows)
            require(sha256(ids).hexdigest() == info["predicted_sha256"], name + " decisions")
        ref = data["transitions"][name]
        for split, (start, end) in prove.SPLITS.items():
            item = ref[{"all": "overall", "easy": "ARC-Easy", "challenge": "ARC-Challenge"}[split]]
            result = prove.counts(prove.summary(rows[start:end]))
            keys = ("rows", "recode", "correct", "changed", "lost", "gained", "switched")
            require(tuple(item[k] for k in keys) == result, name + " split " + split)
        exact = record["changed_words"] == 0
        require(exact == (record["final_logits_sha256"] == base["final_logits_sha256"])
                == (record["changed_vocabulary_rows"] == 0), "missing vocabulary match")
        if exact:
            require(record["scores_sha256"] == base["scores_sha256"], name + " inconsistent scores")

    reports = json.loads((folder / "proofs.json").read_text()) if check_proofs else {}
    for key, rows in tables.items():
        require(all(r[:3] == b[:3] and r[4:24] == b[4:24]
                    for r, b in zip(rows, tables["stock-off"], strict=True)), "different reference or labels")
        meta = prove.emit(rows)[1]
        if check_proofs:
            report = reports[key].copy()
            proof = report.pop("proof")
            require(proof["exported_bytes_and_positions"] and report == meta, "mismatched proof record for " + key)
    exact = []
    for j, tag in enumerate(NAMES):
        name = "stock-" + tag
        run = runs[name]
        disabled = sorted(v for i, v in enumerate(OPTIONS) if j & 1 << i)
        require(run.get("disabled", []) == disabled and run["optimized"] and run["files"] == base["files"]
                and run["inventory"]["projection_inputs_sha256"] == data["source"]["projection_inputs_sha256"],
                "compiler matrix mismatch for " + name)
        if run["changed_words"] == 0:
            exact.append(name)
    minimal = [n for n in exact if not any(set(runs[m].get("disabled", [])) < set(runs[n].get("disabled", []))
                                            for m in exact)]
    require(minimal == data["minimal"] == ["stock-scale-div"] and
            exact == data["exact"] == ["stock-scale-div", "stock-norm-scale-div"], "changed minimum")
    if witness:
        lines = []
        for i in IDS:
            for j, tag in enumerate(NAMES):
                r = tables[runs["stock-"+tag]["paired"]["key"]][i]
                b = ", ".join("true" if j & 1 << k else "false" for k in range(3))
                lines.append((b, f"{int.from_bytes(r, 'little'):088x}"))
        actual = re.findall(r"^  \| ([a-z, ]+) => 0x([0-9a-f]+)$", (HERE / "Policy.lean").read_text(), re.M)
        require(lines == actual, "two-row Lean witness differs from captured scores")
    return data, tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=HERE / "evidence/passes-1.24.4")
    args = parser.parse_args()
    data, _ = load(args.folder, witness=args.folder.name != "passes-1.32.0")
    print("Disabled passes                         Different words    Lost   Gained    Wrong→wrong")
    for tag in NAMES:
        k = "stock-" + tag
        item = data["transitions"][k]["overall"]
        count = data["runs"][k]["changed_words"]
        print(f"{tag:36}{count:>18,}{item['lost']:>8}{item['gained']:>9}{item['switched']:>15}")
    print("Minimum among the eight configurations:", data["runs"][data["minimal"][0]]["disabled"])


if __name__ == "__main__":
    main()
