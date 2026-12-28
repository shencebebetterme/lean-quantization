"""Generate sharp first-winner certificates. Lean checks every proposed bound and witness."""

from dataclasses import dataclass


SIGN = 1 << 63
BIN = 1 << 52
LIMIT = 2047 * BIN
UNIT = 1 << 1074
PATHS = ("recode", "raw")


def key(bits):
    return bits if bits < SIGN else -(bits - SIGN)


def word(k):
    return k if k >= 0 else SIGN - k


def units(k):
    e, f = divmod(abs(k), BIN)
    magnitude = f if e == 0 else (BIN + f) << (e - 1)
    return magnitude if k >= 0 else -magnitude


def floor_key(u):
    """Greatest finite key with value <= u, or the exterior lower sentinel."""
    low, high = -LIMIT, LIMIT
    while high - low > 1:
        mid = (low + high) // 2
        if units(mid) <= u:
            low = mid
        else:
            high = mid
    return low


def dyadic(n):
    # n is a nonnegative distance in units of 2^-1074.
    shift = min((n & -n).bit_length() - 1, 1074) if n else 1074
    return dict(numerator=n >> shift, denominatorPower=1074 - shift)


@dataclass(frozen=True)
class Pair:
    sample: int
    pick: int
    rival: int
    a: int
    b: int

    @property
    def spot(self):
        return [self.sample, self.pick, self.rival]

    @property
    def earlier(self):
        return self.rival < self.pick

    @property
    def gap(self):
        return self.a - self.b

    def flip(self):
        """Try ties for an earlier rival and adjacent keys for a later one."""
        mid = floor_key((self.a + self.b) // 2)
        choices = ((k, k if self.earlier else k + 1) for k in (mid - 1, mid, mid + 1))
        return min((max(abs(self.a - units(u)), abs(self.b - units(v))), word(u), word(v))
                   for u, v in choices if -LIMIT < u <= v < LIMIT)

    def certificate(self, failure, path):
        # Local winner index in either [0, pick) or (pick, n).
        index = self.rival if self.earlier else self.rival - self.pick - 1
        direction = 2 * path + int(not self.earlier)
        result = index << (8 * direction)
        if self.gap < 2 * failure:
            low = floor_key(self.a - failure)
            high = -floor_key(-self.b - failure)
            result |= (word(low) | (word(high) << 64)) << (32 + 128 * direction)
        return result


def competitors(records, path):
    for sample, row in enumerate(records):
        scores, p = row[path], row[path + 2]
        keys = [key(int.from_bytes(scores[i:i + 8], "little")) for i in range(0, len(scores), 8)]
        if any(abs(k) >= LIMIT for k in keys) or p != max(range(len(keys)), key=keys.__getitem__):
            raise ValueError(f"invalid {PATHS[path]} scores or winner on sample {sample}")
        for segment in (range(p), range(p + 1, len(keys))):
            if segment:
                q = max(segment, key=keys.__getitem__)
                yield Pair(sample, p, q, units(keys[p]), units(keys[q]))


def propose(records):
    if len(records[0][0]) < 16:
        raise ValueError("a sharp flip threshold requires at least two classes")
    proof = [0] * len(records)
    result = {}
    millionth = True
    for path, name in enumerate(PATHS):
        pairs = list(competitors(records, path))
        closest = min(pairs, key=lambda c: (c.gap, not c.earlier))
        failure, u, v = closest.flip()
        witness = closest
        for pair in pairs:
            if pair.gap < 2 * failure:
                d, a, b = pair.flip()
                if d < failure:
                    failure, u, v, witness = d, a, b, pair
        for pair in pairs:
            proof[pair.sample] |= pair.certificate(failure, path)
        radius = dyadic(closest.gap)
        if closest.gap:
            radius["denominatorPower"] += 1
        radius["inclusive"] = not closest.earlier
        result[name] = dict(gap=dyadic(closest.gap), earlier=closest.earlier, gapAt=closest.spot,
                            rationalRadius=radius,
                            failure=dyadic(failure), failureAt=witness.spot,
                            replacements=[f"0x{u:016x}", f"0x{v:016x}"])
        millionth &= 2 * UNIT + int(closest.earlier) <= 1_000_000 * closest.gap
    result["oneMillionth"] = millionth
    return result, proof


def roots(report):
    names = ["recodeSharp", "rawSharp", "preserved"]
    if report["oneMillionth"]:
        names.append("oneMillionth")
    return tuple(f"ScoreReplay.{name}" for name in names)


def term(value):
    return f"dyadic {value['numerator']} {value['denominatorPower']}"


def spot(at):
    return "⟨" + ", ".join(map(str, at)) + "⟩"


def source(classes, report, certs, block, concat):
    n = classes - 1
    lines = ["namespace ScoreReplay", "open Quantization.Score Quantization.Score.Margin",
             "set_option maxHeartbeats 4000000", "set_option maxRecDepth 4096"]
    for name in PATHS:
        item = report[name]
        lines.append(f"def {name}Limits : Limits := ⟨{term(item['gap'])}, "
                     f"{str(item['earlier']).lower()}, {term(item['failure'])}⟩")
    proofs = []
    for start in range(0, len(certs), block):
        part = certs[start:start + block]
        terms = ", ".join(hex(k) for k in part)
        proofs.append(f"bands{start}")
        lines.extend([f"theorem bands{start} : Bands {classes} recodeLimits rawLimits block{start} :=",
                      f"  check_sound (certs := [{terms}]) (by decide +kernel)"])
    lines.extend([f"theorem bands : Bands {classes} recodeLimits rawLimits items :=",
                  "  " + concat(proofs, "Bands.append")])
    for name in PATHS:
        item = report[name]
        a, b = item["replacements"]
        lines.extend([f"theorem {name}Sharp : Sharp {n} items .{name} {name}Limits",
                      f"    {spot(item['gapAt'])} {spot(item['failureAt'])} {a} {b} :=",
                      f"  bands.{name}.sharp checked (by decide +kernel) (by decide +kernel)"])
    lines.append(f"""theorem preserved (d e : Nat) (hd : 0 < d)
    (ha : 2*e + recodeLimits.earlier.toNat ≤ d*recodeLimits.gap)
    (hb : 2*e + rawLimits.earlier.toNat ≤ d*rawLimits.gap) :
    Preserves {n} items result d e :=
  Stable.preserves ((recodeSharp.rational d hd e).mpr ha)
    ((rawSharp.rational d hd e).mpr hb) checked""")
    if report["oneMillionth"]:
        lines.extend([f"theorem oneMillionth : PreservesTo {n} items result 1000000 (dyadic 1 0) :=",
                      "  bands.preservesTo checked (by decide +kernel) (by decide +kernel) (by decide +kernel)"])
    lines.append("end ScoreReplay\n")
    return "\n".join(lines)
