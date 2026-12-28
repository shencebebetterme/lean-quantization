"""Recover the literal buffers and summary reachable from the exported Checked theorem.

This intentionally accepts a small grammar of Lean expressions. A changed
export format or a new way to build lists should fail closed until reviewed.
"""

import json


FILES = ("recode.scores.bin", "raw.scores.bin", "recode.pred.bin", "raw.pred.bin", "labels.bin")
COUNTS = ("rows", "recodeCorrect", "rawCorrect")
LISTS = ("changes", "regressions", "improvements", "wrongSwitches")
ROOTS = tuple(f"ScoreReplay.{name}" for name in (
    "checked", "predictions", "from_bytes", "changes", "distinct", "balanced", "totals"
))


class Export:
    """Index lean4export 3.1 names, expressions and the declarations of interest."""

    def __init__(self, stream, *, namespace="ScoreReplay"):
        if json.loads(next(stream))["meta"]["format"]["version"] != "3.1.0":
            raise ValueError("unexpected lean4export format")
        self.names = {0: ""}
        self.expr = {}
        self.defs = {}
        self.thms = {}
        for raw in stream:
            entry = json.loads(raw)
            if "in" in entry:
                # Never collapse «a.b» into a two-component name or conflate
                # numeric name atoms with strings in the accepted grammar.
                atom = entry.get("str")
                name = None
                if atom and atom["str"].isascii() and atom["str"].isidentifier():
                    parent = self.names[atom["pre"]]
                    if parent is not None:
                        name = f"{parent}.{atom['str']}" if parent else atom["str"]
                self.names[entry["in"]] = name
            if "ie" in entry:
                i = entry["ie"]
                if i in self.expr:
                    raise ValueError(f"duplicate expression index {i}")
                self.expr[i] = entry
            if "def" in entry:
                decl = entry["def"]
                name = self.names[decl["name"]]
                if name and name.startswith(namespace + "."):
                    if name in self.defs:
                        raise ValueError(f"duplicate declaration {name}")
                    self.defs[name] = decl["value"]
            if "thm" in entry:
                decl = entry["thm"]
                name = self.names[decl["name"]]
                if name and name.startswith(namespace + "."):
                    if name in self.thms:
                        raise ValueError(f"duplicate theorem {name}")
                    self.thms[name] = decl["type"]

    def spine(self, i):
        """Decompose a curried application into a constant and its arguments."""
        args = []
        while "app" in self.expr[i]:
            app = self.expr[i]["app"]
            args.append(app["arg"])
            i = app["fn"]
        return self.names[self.expr[i]["const"]["name"]], args[::-1]

    def call(self, i, head, arity):
        actual, args = self.spine(i)
        if actual != head or len(args) != arity:
            raise ValueError(f"expected {head}/{arity}, got {actual}/{len(args)}")
        return args

    def nat(self, i, max_digits=4933):
        typ, literal, instance = self.call(i, "OfNat.ofNat", 3)
        self.call(typ, "Nat", 0)
        if self.call(instance, "instOfNatNat", 1) != [literal]:
            raise ValueError("unexpected natural number instance")
        digits = self.expr[literal]["natVal"]
        # The default covers 256 binary64 words. Convert in chunks to avoid
        # raising Python's process-wide int digit limit.
        if not 1 <= len(digits) <= max_digits or not digits.isascii() or not digits.isdecimal():
            raise ValueError("malformed or oversize natural number literal")
        value = 0
        for pos in range(0, len(digits), 512):
            chunk = digits[pos:pos + 512]
            value = value * 10**len(chunk) + int(chunk)
        return value

    def elements(self, expr, type_name):
        # Only explicit List.append/cons/nil and block constants are allowed.
        pending = [expr]
        count = 0
        while pending:
            i = pending.pop()
            head, args = self.spine(i)
            if head == "List.append":
                typ, left, right = args
                pending.extend((right, left))
            elif head == "List.cons":
                typ, item, tail = args
                yield item
                count += 1
                pending.append(tail)
            elif head == "List.nil":
                typ, = args
            elif type_name == "Quantization.Score.Row" and head == f"ScoreReplay.block{count}" and not args:
                pending.append(self.defs[head])
                continue
            else:
                raise ValueError(f"invalid {type_name} list at index {count}")
            self.call(typ, type_name, 0)

    def recover(self, classes):
        """Follow the statement, including offsets and block order, back to bytes."""
        if "ScoreReplay.checked" not in self.thms:
            raise ValueError("missing checked theorem")
        nc, start, rows, summary = self.call(self.thms["ScoreReplay.checked"], "Quantization.Score.Checked", 4)
        if self.nat(nc) != classes or self.nat(start) != 0:
            raise ValueError("unexpected class count or starting offset")
        self.call(rows, "ScoreReplay.items", 0)
        self.call(summary, "ScoreReplay.result", 0)
        out = {name: bytearray() for name in FILES}
        widths = (classes * 8, classes * 8, 1, 1, 1)
        for item in self.elements(self.defs["ScoreReplay.items"], "Quantization.Score.Row"):
            row = self.call(item, "Quantization.Score.Row.mk", 5)
            for name, width, field in zip(FILES, widths, row):
                out[name].extend(self.nat(field).to_bytes(width, "little"))
        fields = self.call(self.defs["ScoreReplay.result"], "Quantization.Score.Summary.mk", 7)
        result = {k: self.nat(i) for k, i in zip(COUNTS, fields[:3])}
        for key, i in zip(LISTS, fields[3:]):
            result[key] = [self.nat(x) for x in self.elements(i, "Nat")]
        return out, result

    def stability(self, classes):
        """Read exact dyadics, extremal coordinates and finite adversarial words."""
        ns = "Quantization.Score.Margin."

        def dyadic(i):
            numerator, power = self.call(i, ns + "dyadic", 2)
            exp = self.nat(power)
            if exp > 1074:
                raise ValueError("out-of-range dyadic exponent")
            return dict(numerator=self.nat(numerator), denominatorPower=exp)

        def spot(i):
            return [self.nat(arg) for arg in self.call(i, ns + "Spot.mk", 3)]

        def dimensions(n, items):
            self.call(items, "ScoreReplay.items", 0)
            if self.nat(n) + 1 != classes:
                raise ValueError("wrong width in stability theorem")

        result = {}
        for path in ("recode", "raw"):
            i = self.thms[f"ScoreReplay.{path}Sharp"]
            n, items, side, limits, gap_at, fail_at, u, v = self.call(i, ns + "Sharp", 8)
            dimensions(n, items)
            self.call(side, ns + "Path." + path, 0)
            name = f"ScoreReplay.{path}Limits"
            self.call(limits, name, 0)
            gap, earlier, failure = self.call(self.defs[name], ns + "Limits.mk", 3)
            flag, args = self.spine(earlier)
            if args or flag not in ("Bool.true", "Bool.false"):
                raise ValueError("invalid tie flag in stability theorem")
            delta = dyadic(gap)
            radius = dict(numerator=delta["numerator"], inclusive=flag == "Bool.false",
                          denominatorPower=delta["denominatorPower"] + int(delta["numerator"] != 0))
            result[path] = dict(gap=delta, earlier=flag == "Bool.true", gapAt=spot(gap_at),
                                rationalRadius=radius,
                                failure=dyadic(failure), failureAt=spot(fail_at),
                                replacements=[f"0x{self.nat(x):016x}" for x in (u, v)])
        root = "ScoreReplay.oneMillionth"
        result["oneMillionth"] = root in self.thms
        if root in self.thms:
            n, items, summary, scale, units = self.call(self.thms[root], ns + "PreservesTo", 5)
            dimensions(n, items)
            self.call(summary, "ScoreReplay.result", 0)
            if self.nat(scale) != 1_000_000 or dyadic(units) != dict(numerator=1, denominatorPower=0):
                raise ValueError("incorrect scale in one-millionth theorem")
        return result


def confirm_inputs(stream, classes, files, expected, stability=None):
    proof = Export(stream)
    recovered, observed = proof.recover(classes)
    for name in FILES:
        if recovered[name] != files[name]:
            raise ValueError(f"exported theorem does not cover the exact bytes of {name}")
    if observed != expected:
        raise ValueError("exported theorem does not contain the expected summary")
    if stability is not None and proof.stability(classes) != stability:
        raise ValueError("exported stability theorem differs from the proposed limits or witnesses")
