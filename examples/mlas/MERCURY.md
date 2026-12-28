# A zero activation row changed an ARC answer

[简体中文](MERCURY.zh-CN.md) · [ARC protocol](ARC.md) · [Qwen2.5](QWEN.md) · [Original layout](DIRECT.md)

On `Mercury_407327`, a 91-token ARC-Challenge prompt, **one of 81,536
integers** changed from **1,134 to 0**. The winning answer changed from
A to the correct D, both among the four choices and across the entire
151,936-token vocabulary. This comparison holds the first 27 projection
permutations and 23 earlier scalar corrections fixed.

## Check the evidence locally

From the repository root, with Python and the pinned Lean toolchain, run

```bash
python3 examples/mlas/mercury.py
```

This reads the [bundled tensors](mercury/manifest.json) without model
downloads, NumPy, ORT or QEMU. [Mercury.lean](Mercury.lean) checks the
two integer matrices and full vocabulary rows against an explicit
specification. The winner on each side survives independent
perturbations of **±1/64 to every score**, measured on the exact
binary32 lattice in units of 2⁻¹⁴⁹. The same guarantee holds over the
four choices alone. The smallest full-vocabulary gap is 0.052337646484375.

| Corrected events | A (362) | B (425) | C (356) | D (422) | Winner |
|---:|---:|---:|---:|---:|:---:|
| 23 | 16.36464 | 13.45898 | 14.79208 | 15.73204 | A |
| 24 | 16.13339 | 14.47920 | 13.28420 | 16.18572 | D |

The table rounds for display. The check uses the original binary32
words. [Negative tests](test_mercury.py) change an input byte, a
second integer, a losing option and an unrelated vocabulary score.
The last case also tests a smaller winning margin with the same winner.

## Where the integer came from

In layer 3's MLP down projection, all **4,864** activation codes in
row 24 equal their zero point, **253**. Their centered dot product
with every weight column is zero. But the AVX2 signed pair at channels
2246 and 2247 of column 62 uses weights −7 and −127. Its uncentered
sum is 253 × (−7 − 127) = −33,902. Clipping to −32,768 before the
zero-point subtraction leaves **+1,134**. All other 895 entries in
this row are zero. All indices in this report start at zero.

Fifteen rows of this activation matrix are entirely centered zeros.
The pair alone reads 253 twice on every row from 1 to 90, causing
90 clipping events. We compared the following two layouts.

- In the first, the first 27 signed projections use the
  [two-table permutation](../qwen/). The remaining projections keep
  the original order.
- In the second, projection 27 also uses the permutation. It is the
  only additional change and removes all 90 events.

The [diagnostic graph](arc_gain.py) inserts a standard int32 Add
immediately after projection 27 in the first layout. One extra tensor
subtracts 1,134 at column 62 in the first `k` affected rows. In this
fixed graph, the final vocabulary rows at `k = 0` and `k = 90` exactly
reproduce the two layouts above. Reverting the Add and diagnostic
outputs restores the serialized first graph byte for byte.

[One ORT session](arc_gain_worker.py) ran the counts
`0, 90, 45, 22, 33, 27, 24, 23, 24, 23`. Bisection maintains one
incorrect and one correct answer and only finds a neighboring change.
It assumes no monotonicity. Repeating 24 then 23 reproduces both
integer tensors and all vocabulary bytes. Between 23 and 24 only
cell `[24, 62]` changes. Applying the adjacent **2247 ↔ 2248** swap
alone in the original published graph still answers A on this prompt.

## Reproduce the full graph

Follow the [ARC setup](ARC.md#reproduce) for Qwen2.5 and run

```bash
"$PY" examples/mlas/arc.py --family qwen25 --output "$QOUT" --cache "$CACHE" \
  --qemu "$QEMU" --guest-only --gain --adjacent --jobs 4
```

This uses the unmodified ONNX Runtime 1.24.4 CPU provider, QEMU
Haswell-v2, disabled graph optimizations and four intra-op threads.
The `--gain` path takes the first incorrect-to-correct change in
the fixed ARC prefix. [Correction.lean](Correction.lean) checks the
actual weights, the entire activation row, both integer tensors and
the widened accumulation model for all 896 outputs of this row.
[mercury.py](mercury.py) also compares the live tensors, model hashes,
prompt hash and score captures against the bundled evidence. Use
`--replay` to recheck a completed capture without starting QEMU.

The integer archive contains the row-major uint8 activation matrix,
the raw 91 × 896 int32 matrix and all ten adjusted matrices. The
score files each contain one complete vocabulary row for the last
token. All multibyte fields are little-endian. The manifest also pins
all ten score hashes. Offline replay verifies the stored bytes and
does not evaluate the model. The graph intervention uses the measured
events from this prompt. It is a diagnostic experiment. Tokenization,
graph execution and floating-point propagation between the two
checked boundaries remain empirical.

[ARC sources and attribution](ARC.md#attribution) apply to the derived
data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The bundle includes no question text or model files.
