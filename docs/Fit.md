# Can another multiplier avoid the correction?

For fixed signed-byte zero points, `qfit` returns **all** legal positive signed-int32 multipliers and shifts matching a requested signed-byte function. The returned intervals are inclusive. The function can come from exact rational arithmetic or from an observed input/output table.

```sh
lake build
.lake/build/bin/qfit ratio 3 256 0 0
.lake/build/bin/qfit ratio 1 2 0 0   # exits 1, no solution
```

The positional arguments to `ratio` are `NUMERATOR DENOMINATOR INPUT_ZP OUTPUT_ZP`. The source rounds `(x - INPUT_ZP) * NUMERATOR / DENOMINATOR` to nearest even, adds the output zero point and clips to signed int8. The target is TOSA scale32 SINGLE_ROUND with the supplied zero points.

| Scale ratio, zero points 0 | One-operation result | Evidence |
|---|---|---|
| 1/2 | Impossible, even if both target zero points may change | [Three-point obstruction](../Quantization/Obstruction.lean) |
| 3/256 | Increasing the original multiplier by one fixes the only error, at −128 | [Kernel-checked realization](../Quantization/FitExamples.lean) |
| 1/3 | Exact output bytes are attainable despite the non-dyadic ratio | [A checked example at shift 32](../Quantization/FitExamples.lean) |

Agreement covers the final signed-byte codes. The ratio itself may change. Do not apply a replacement where unrounded intermediates, wider input types, calibration metadata or saturation events must also be preserved.

## Why half fails

Nearest even maps equally spaced inputs −1, 1 and 3 to 0, 0 and 2. For any single RESCALE the three pre-division numerators are equally spaced, say `a, b, c` with `a+c=2b`. The first two outputs are strictly inside the clipping interval. Their floor quotients must coincide. If `a` and `b` belong to the same floor interval of width `d`, then `c=2b−a` can advance at most one interval. The jump from 0 to 2 is impossible. This proof allows arbitrary shifts, multipliers and both zero points.

## Why 3/256 succeeds

At shift 37, multiplier 1,610,612,736 represents the exact ratio. Input −128 lands at −1.5. SINGLE_ROUND returns −1, while the source returns −2. With multiplier 1,610,612,737 the product moves slightly below the tie and all other inputs keep their desired outputs. The largest feasible shift is 37. Its multiplier interval is [1,610,612,737, 1,623,294,726].

The solver considers shifts 2 through 62, skipping those that violate TOSA's centered-input bounds. For each input let `v=x−iz`, `y` be the desired output, `d=2^s` and `h=d/2`. For an interior output code it imposes

```text
(y − oz)*d − h ≤ v*m ≤ (y − oz)*d − h + d − 1
```

At −128 the lower inequality disappears. At 127 the upper inequality disappears. Each surviving inequality gives an interval for `m`, reversing direction for negative `v` and handling `v=0` separately. Intersect all 256 rows with the positive signed-int32 domain. For 3/256 the resulting 24 nonempty intervals contain 25,363,972 legal parameter pairs. The tool picks the lower endpoint at the greatest feasible shift. This deterministic policy does not optimize execution time.

[`Fit.solve_iff`](../Quantization/Fit.lean) proves a pair is represented in the result exactly when it is legal and reproduces the entire desired function. `Fit.candidate_sound` and `Fit.candidate_none_iff` justify the selected pair and the impossible verdict. An independent [Python test](../tests/fit.py) computes the endpoints by binary search on monotone clipped outputs.

## Supply a measured table

Provide 256 whitespace-separated signed output codes, in ascending input order from −128 to 127. Here the source is the existing Lean executable. Substitute independently collected values for a backend-specific audit.

```sh
.lake/build/bin/qaudit rows 1610612736 37 0 0 | tail -n +2 | cut -d, -f2 | .lake/build/bin/qfit table 0 0
```

A verdict on a table assumes those measurements are complete and representative of a deterministic lane function. It covers that table only. Both modes exit 0 for a solution, 1 for impossibility and 2 for malformed input.

## Emit an actual single-operation target

With the [backend dependencies](ONNX.md) installed, opt in to retuning during conversion.

```sh
demo=$(mktemp -d)
python scripts/make_example.py "$demo/source.onnx" --kind retune
python scripts/lower_onnx.py --fit "$demo/source.onnx" "$demo/target"
cat "$demo/target/edge_0.mlir"
lake env lean "$demo/target/Proof.lean"
```

The converter uses one operation if every failing channel can be retuned, and otherwise emits the [input-mask repair](../examples/tosa/README.md). It writes a `Fit.Solution` theorem for each changed multiplier or shift and rechecks the chosen constants with the kernel. The [backend test](../tests/lowering.py) executes a mixed three-channel graph in the TOSA reference model. Only the first channel needs retuning.

The exact-ratio eligibility checks on ONNX extraction still apply. In particular the stand-alone `ratio 1 3` example is an exact mathematical source. An arbitrary floating-point ONNX division by three is outside the extractor's supported domain.
