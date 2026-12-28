"""Read the inputs and all seven aggregates from the exact theorem sent to Nanoda."""
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]/"scores"))
from score_export import Export

CHOICE = "Quantization.Choice."
SUMMARY = "Quantization.Score.Summary."


def confirm(stream, data, radius, offset, counts, expected):
    exp = Export(stream, namespace="ArcTrial")
    goal = exp.thms["ArcTrial.result"]
    e, start, rows, summary, totals = exp.call(goal, CHOICE+"Report", 5)
    exp.call(e, "ArcTrial.radius", 0)
    if exp.nat(exp.defs["ArcTrial.radius"]) != radius or exp.nat(start) != offset:
        raise ValueError("wrong offset or stability radius")
    if tuple(map(exp.nat, exp.call(totals, CHOICE+"Totals.mk", 7))) != counts:
        raise ValueError("wrong exported counts")

    def contents(root, prefix, append):
        pending, names = [root], set()
        while pending:
            index = pending.pop()
            name, args = exp.spine(index)
            if args or not name or not name.startswith("ArcTrial."+prefix) or name in names:
                raise ValueError("unexpected certificate tree")
            names.add(name)
            body = exp.defs[name]
            fn, args = exp.spine(body)
            if fn != append:
                yield body
                continue
            if fn == "List.append":
                typ, left, right = args
                exp.call(typ, "Nat", 0)
            else:
                left, right = args
            pending.extend((right, left))

    recovered = bytearray()
    for expr in contents(rows, "r", "List.append"):
        n, value = exp.call(expr, CHOICE+"records", 2)
        width = exp.nat(n)
        if not 1 <= width <= 128:
            raise ValueError("bad block size")
        recovered.extend(exp.nat(value, max_digits=13600).to_bytes(44*width, "little"))
    if recovered != data:
        raise ValueError("exported records differ from the captured rows")

    actual = [0, 0, 0, [], [], [], []]
    for expr in contents(summary, "s", SUMMARY+"merge"):
        fields = exp.call(expr, SUMMARY+"mk", 7)
        for i, f in enumerate(fields[:3]):
            actual[i] += exp.nat(f)
        for i, f in enumerate(fields[3:], 3):
            actual[i].extend(exp.nat(item) for item in exp.elements(f, "Nat"))
    if tuple(actual) != expected:
        raise ValueError("exported transition positions differ from the observed records")
