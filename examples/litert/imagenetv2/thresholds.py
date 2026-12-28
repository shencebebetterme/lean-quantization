"""Integer boundaries for rounding the positive binary32 product to an output code."""

from corpus import check


def thresholds(num, den, m, shift):
    """The multiplier is num/den. Entry j is the first integer input reaching code j."""
    check(0 < num < 2**24 and den & (den - 1) == 0 and den > 0 and
          2**30 <= m < 2**31 and 32 <= shift <= 62, "invalid scale")
    table, ordinary = [-(1 << 30)], [-(1 << 30)]
    for j in range(1, 256):
        b = 2 * j - 1
        # H = j - 1/2 is exactly representable and has an even significand.
        # Half the spacing above H is 2^(bit_length(b)-26). For even j,
        # H is not a power of two and the spacing below is the same.
        radius = 1 << b.bit_length()
        d = num << 26
        if j & 1:
            # The upper midpoint still rounds to H, then to j-1.
            first = (((b << 25) + radius) * den) // d + 1
        else:
            # The lower midpoint rounds to H, then to j.
            first = (((b << 25) - radius) * den + d - 1) // d
        fixed = ((b << (shift - 1)) + m - 1) // m
        check(table[-1] < first < 1 << 30 and ordinary[-1] < fixed < 1 << 30,
              "threshold out of range")
        check(ordinary[-1] <= first and table[-1] <= fixed, "more than one code of drift")
        table.append(first)
        ordinary.append(fixed)
    return [*table, 1 << 30]
