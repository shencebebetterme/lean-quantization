# Which channel owns the scale after Transpose?

[中文说明](README.zh-CN.md) · [Project](../../README.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-quantization)

A deployment rewrite moves a signed INT8 QuantizeLinear → DequantizeLinear pair (QDQ) across a Transpose. The channel axis must move with the data. In this example the input has shape `[1,3,3,2]` in NCHW order. The permutation `[0,2,3,1]` produces `[1,3,2,3]` in NHWC order. Both channels and height have length three. A scale vector attached to height passes shape checking.

The source exposes the transposed Q codes and DQ values. The candidate transposes the input and then exposes Q and DQ. In the failing candidate we deliberately omitted the new axis on both nodes. ONNX uses axis 1 where axis 3 is needed. ONNX ReferenceEvaluator and ONNX Runtime CPU with optimizations disabled and enabled each matched their own graph.

| Recorded graph pair | Normalized axes | Wrong channel reads | Changed calibration codes | Changed calibration values | Changed probe values |
|---|---|---:|---:|---:|---:|
| [NCHW to NHWC](nchw.json) | 1 → 3, written as −1 | 0/18 | 0 | 0 | 0 |
| [NHWC to NCHW](nhwc.json) | 3 → 1, default | 0/24 | 0 | 0 | 0 |
| [Omitted destination axis](omitted.json) | 1 → 1, default | 12/18 | 12 | 0 | 7 |

The first calibration tensor contains positive multiples of 1/2. All are exactly representable at each scale and fit without clipping. The probe includes ties and saturation. At output index 1 the input at index 6 is 1/8. The intended channel 1 divides by 1/4, rounds 1/2 to even and adds −3. It emits code −3 and value 0. Height selects channel 0, divides by 1/8 and adds 5. It emits code 6 and value 1/8. Restoring axis −1 on both nodes gives the first row.

## Replay offline

Run from the repository root with Lean 4.35.0 and Python 3.10+.

```sh
lake --wfail build Quantization.QAxis
out=$(mktemp -d)
python3 -S scripts/qdq_axis.py examples/axis/nchw.json --write "$out/Good.lean"
python3 -S scripts/qdq_axis.py examples/axis/nchw.json --verify "$out/Good.lean"
for mode in --write --verify; do
  status=0
  python3 -S scripts/qdq_axis.py examples/axis/omitted.json "$mode" "$out/Bad.lean" || status=$?
  test "$status" -eq 1 || exit 1
done
```

| Exit | Meaning |
|---|---|
| 0 | The typed record satisfies the transport and runtime checks. |
| 1 | A checked refusal with `axis_mismatch`, `channel_parameter_mismatch` or `runtime_mismatch`. |
| 2 | Malformed or unsupported input, missing or stale certificate, file error or failed Lean replay. |

The same JSON report and exit status apply to a bare check, issuance and verification. `--write` requires a new file. `--verify` first compares the supplied bytes with a newly generated certificate. The proof contains a SHA-256 digest of the entire JSON and typed data for both quantizers, both inputs and all 12 measured frames. Even one extra newline changes the certificate. Only regenerated source reaches `lean --trust=0`. The [offline tests](../../tests/axis_replay.py) exchange the three proofs in all six wrong pairings, append executable Lean to an inert candidate, and challenge every runtime stream.

## What Lean establishes

- The [layout proof](../../Quantization/QAxis/Layout.lean) reconstructs row-major addresses. Reading and writing are inverses. Each input is read exactly once. With at least two channels, identical channel numbers at every output require `perm[targetAxis] = sourceAxis`.
- [Quantizer.identifiable](../../Quantization/QAxis/Quantizer.lean) recovers the zero point from input zero. One neighboring code, chosen to avoid clipping, then determines the scale. This uses the pair of code and dequantized value.
- [Plan.aligned_iff and Trace.check_iff](../../Quantization/QAxis.lean) establish necessity and sufficiency for the stated contract on well-formed plans. The axis and both parameter vectors determine whether the channel and Q/DQ pair agree at every position for **all integer-grid inputs**. The trace additionally checks the six measured frames for each input against the original exact model. The certificate derives `AxisReplay.result` from the closed witness via `Trace.sound`.
- `AxisReplay.counts` checks the positions, channel mismatches and four reference difference counts even on refusal. For the omitted axis, Lean also verifies the two graphs individually, the equal calibration DQ lists and the first probe counterexample. A refusal only refutes this strict contract. With [identical coefficients](../../tests/QAxis.lean), every numerical output can agree on every input despite different channel reads.

Run `python3 -S tests/axis_pair.py` for an [independent comparison](../../tests/axis_pair.py) of the three typed records. It proves the first and second inputs to the checker differ, and that the omitted-axis case holds the first plan’s layout, source parameters, test inputs and source measurements fixed. It compares optimized ORT outputs across records and directly refutes preservation on a constant input of 2/16. The test runs `leanchecker` and replays 21 theorem roots with Nanoda.

## Repeat the CPU capture

The recorded environment used CPython 3.13.2 on Linux x86-64. The optional [producer](../../scripts/capture_axis.py) accepts a new or empty output directory. The three files require 36 graph executions.

```sh
out=$(mktemp -d)
python3.13 -m venv "$out/venv"
py="$out/venv/bin/python"
"$py" -m pip install --only-binary=:all: numpy==2.1.3 onnx==1.20.1 onnxruntime==1.24.4
"$py" scripts/capture_axis.py "$out/fresh"
for i in nchw nhwc omitted; do
  cmp "examples/axis/$i.json" "$out/fresh/$i.json" || exit 1
done
"$py" tests/axis_backends.py
```

The [additional sweep](../../tests/axis_backends.py) includes all permutations and all source axes on rank 2–4 tensors of extent two, two higher ranks, a 64-channel tensor, independent scale and zero-point edits, and repeated coefficients. Across 244 graph pairs, 2,928 executions yielded 45,360 (Q, DQ) pairs matching exact Python fractions for their own graph. The full run issued and verified all 244 certificates, including 123 refusals. The default sweep runs the Lean checks on six boundary and repeated-coefficient cases. Use `"$py" tests/axis_backends.py --all-certificates` to replay every pair.

To try another plan, pass `--case` with a JSON object containing `plan`, `calibration` and `probe`. The last two fields are flat input arrays. This example reuses the environment above and deliberately keeps an old axis when the coefficient pairs are identical.

```sh
cat >"$out/case.json" <<'JSON'
{
  "plan": {
    "shape": [2, 2], "perm": [1, 0],
    "source": {"axis": 0, "steps": [2, 2], "zeros": [-5, -5]},
    "target": {"axis": 0, "steps": [2, 2], "zeros": [-5, -5]}
  },
  "calibration": [1, 2, 3, 4],
  "probe": [-32768, -3, 5, 32767]
}
JSON
"$py" scripts/capture_axis.py "$out/custom" --case "$out/case.json"
status=0
python3 -S scripts/qdq_axis.py "$out/custom/custom.json" || status=$?
test "$status" -eq 1
```

Change the target axis to `1` or `null` (omitted) for a passing plan. Use a fresh output directory each time.

## Evidence boundary

This bounded L5 path uses canonical ONNX text, opset 23, IR 10, static rank 2–6, positive dimensions, at most 64 elements and at least two channels. Each graph shares the Q and DQ axis, scale vector and signed-byte zero points. Negative axes count from the end. Inputs are signed 16-bit counts of 1/16. Steps are powers of two from 1 to 256 in the same units. DQ outputs are also counts of 1/16. JSON is limited to 64 KiB.

The producer builds the two fixed graph forms from checked integers and runs them with Q exposed as an output. The offline reader validates the recorded ONNX texts against the plan. It trusts decoding, graph construction and parsing, SHA-256 and the attribution and completeness of observations. Lean checks the exact arithmetic and typed records. General binary32 rounding, opaque models, other optimizations, GPUs and execution of a deployed binary remain outside this proof.
