# Fit one measured ONNX edge

[中文入口](../README.zh-CN.md#实测不能精确表示的尺度比) · [Exact arithmetic checker](ONNX.md) · [Interval search](Fit.md)

A compiler can sometimes preserve every output byte without expressing the scale ratio exactly. This opt-in tool checks one **observed table** against a TOSA `SINGLE_ROUND` model. It leaves the acceptance rules of `inspect_onnx.py` and `lower_onnx.py` unchanged.

## Use a model

From the repository root on Linux x86-64 with Elan installed, run

```sh
lake build
python3.13 -m venv .venv/quant
. .venv/quant/bin/activate
python -m pip install --only-binary=:all: -r requirements-backends.txt
python scripts/measure_onnx.py model.onnx audit --edge y
```

Use a new directory. Replace `y` with the QuantizeLinear **output tensor name**. Omit `--edge` only if there is one direct top-level DQ → Q pair. The command prints its JSON report on stdout and saves it as `audit/report.json` for completed experiments.

| Exit | Status | Decision |
|---:|---|---|
| 0 | `measured_fit` | A legal parameter pair matches the observed table, Lean replay succeeded and the serialized TOSA target reproduced every observation |
| 1 | `no_single_rescale` | A Lean proof excludes all legal positive multipliers and shifts at the original zero points |
| 1 | `runtime_disagreement` or `runtime_warning` | ONNX observations disagree or the numerical run produced a RuntimeWarning. No fitting is attempted |
| 1 | `target_disagreement` | The serialized graph disagreed despite the table proof. The rejected artifacts are named `rejected.*` |
| 2 | Diagnostic on stderr | Unsupported input or failed measurement, validation or proof replay. No new result directory |

Only exit 0 publishes `target.tosa` and `target.mlir`. Evaluate the candidate on the intended deployment backend before replacing an edge. Preserve the original dequantized tensor for any other consumers.

## Four reproducible probes

In the same environment, create small opset 23 models with signed-byte inputs and both zero points set to zero.

```sh
work=$(mktemp -d)
PYTHONPATH=scripts python - "$work" <<'PY'
import sys
from pathlib import Path
from make_example import make_model

for name, a, b in [("third", 0.125, 0.375), ("rounded", 0.1, 16.0),
                   ("conflict", 0.1, 1.0), ("overflow", 2**25, 1.0)]:
    (Path(sys.argv[1]) / (name + ".onnx")).write_bytes(make_model(a, b).SerializeToString())
PY
python scripts/measure_onnx.py "$work/third.onnx" "$work/third"
python scripts/measure_onnx.py "$work/rounded.onnx" "$work/rounded"
python scripts/measure_onnx.py "$work/conflict.onnx" "$work/conflict" || test "$?" = 1
python scripts/measure_onnx.py "$work/overflow.onnx" "$work/overflow" || test "$?" = 1
lake env lean -DwarningAsError=true "$work/rounded/Proof.lean"
lake env lean -DwarningAsError=true "$work/conflict/Proof.lean"
.lake/build/bin/qfit table 0 0 < "$work/third/table.txt"
```

| Stored float32 scales | Result on the pinned CPU stack |
|---|---|
| 0.125 and 0.375 | The ratio is 1/3. Multiplier 1,426,063,361 at shift 32 reproduces all 256 codes |
| 0.1 and 16 | The measured table differs from exact-ratio arithmetic at −80 and 80. Multiplier 1,696,777,204 at shift 38 reproduces the measured values |
| 0.1 and 1 | Fourteen outputs differ from the exact-ratio comparator. Two rows rule out a single rescale |
| 2²⁵ and 1 | At 64 the reference evaluator reports −128 and both ORT sessions report 127. All inputs from 64 to 127 disagree. This is an implementation stress test |

The literal `0.1` is stored as `0x3dcccccd`. At input 80 the exact product is just above 8. Binary32 multiplication rounds it to 8, then division by 16 gives exactly 0.5 and the observed code is 0. Rounding just once with the stored ratio 13421773/2147483648 gives 1.

For the conflict, a single rescale at zero offsets computes `floor(x*r + 1/2)` before clipping. Mapping −15 to −2 requires `r > 1/10`. Mapping 5 to 0 requires `r < 1/10`. The [Lean conflict checker](../Quantization/Measured.lean) rechecks the selected rows across the entire legal shift range, independently of the Python row selection.

## Evidence and scope

- The tool copies a selected pair's attributes, shape and constants into `probe.onnx`. The supplied graph is never executed. Use self-contained, default-domain opset 23, a static nonempty input tensor, scalar positive normal FLOAT scales and explicit scalar INT8 zero points. The default per-frame memory guard is 4,194,304 elements. Adjust with `--max-elements`.
- The probe fills tensors cyclically from −128 to 127 until all codes have appeared, then reverses the complete sequence. Every occurrence is checked against the first ONNX reference value for that code. `rows.csv` stores the first complete sweep, including a separate exact rational comparator. The report records the scale bits, hashes, runtime versions, observed differences and the first disagreement including frame and flat lane.
- The three observations use ONNX ReferenceEvaluator and ONNX Runtime CPU with optimizations disabled and enabled. With ONNX 1.20.1 the reference dispatcher can use its version 21 operator classes on a version 23 model. See `reference_operators`. Unsupported explicit attributes, including `precision=FLOAT` on this reference evaluator, fail closed. The original attributes are retained.
- On agreement without numerical warnings, `qfit table` searches the complete fixed-zero-point space. Inspect `table.txt`, `fit.json`, `Proof.lean` and `lean.log`. The kernel checks a literal 256-entry vector, the full list of differences from exact-ratio arithmetic, and either a [solution](../Quantization/Fit.lean) for every signed input or an impossibility theorem. The solution also covers the 64-bit signed multiply-add-shift. Arm's translator and reference model separately check the serialized TOSA 1.0.2 PRO-INT graph at the original shape. Native compatibility notices are saved in `tosa.log`.

The proof begins at the literal table. Graph extraction, runtime behavior, IEEE-754 semantics, serialization and the mapping between these steps remain empirical. Agreement on these probes gives no guarantee about other kernels, layouts, devices, graph fusions or activation distributions.
