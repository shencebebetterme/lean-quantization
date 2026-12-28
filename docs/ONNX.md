# Check a real ONNX edge and replay the result in Lean

From the repository root, use a fresh CPython 3.13 environment. Only the optional integration tests require ONNX Runtime and Arm's TOSA tools.

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-model.txt
demo=$(mktemp -d)
python scripts/make_example.py "$demo/channels.onnx" --kind channels
python scripts/inspect_onnx.py "$demo/channels.onnx" --emit-lean "$demo/Check.lean" || test "$?" -eq 1
lake env lean "$demo/Check.lean"
```

Replace the model argument with your own self-contained ONNX file. The tool scans direct, top-level `DequantizeLinear → QuantizeLinear` edges. It never executes the supplied model. A downstream consumer of the dequantized value must still see the original value.

| Exit | JSON status | Meaning |
|---:|---|---|
| 0 | `equivalent` | All discovered edges were supported and their output codes matched on every signed input |
| 1 | `mismatch` | All discovered edges were supported and at least one had a counterexample |
| 2 | `unsupported` | No edge, invalid input, unsupported parameters, or incomplete coverage |

Unsupported edges take precedence over mismatches. The JSON retains results for other supported edges. `--emit-lean` writes a **new** file only for a complete supported scan. The generated theorems prove legality and equality to the extracted rational scale ratio. Each agreeing channel gets a proof for all signed bytes. Each differing channel gets a concrete disproof of value equality and a universally quantified repair theorem. The generated file also checks the proposed input mask and the repaired graph’s scalar result. The model decoder and extractor remain part of the trusted input preparation.

For a non-dyadic ratio or inexact binary32 intermediate, a separate [measured-table experiment](Measured.md) can test one static scalar edge. Its theorem starts from observed bytes. The exact gate above keeps the same rejection rules.

## Six-channel example

The example uses input zero point 13 and output zero point −4. Each channel sees all 256 signed input codes.

| Channel | Exact ratio | Multiplier | Shift | Visible differences | Hidden by clipping |
|---:|---:|---:|---:|---:|---:|
| 0 | 1/2 | 1073741824 | 31 | 64 | 0 |
| 1 | 1 | 1073741824 | 30 | 0 | 0 |
| 2 | 3/2 | 1610612736 | 30 | 43 | 21 |
| 3 | 1/4 | 1073741824 | 32 | 32 | 0 |
| 4 | 3/4 | 1610612736 | 31 | 32 | 0 |
| 5 | 1/256 | 1073741824 | 38 | 0 | 0 |

The uncorrected replacement changes 171 of 1,536 output values. For channel 2 the multiply produces 64 exceptional ties. Clipping hides 21 of them. This is why the gate compares the observable result, including the zero point.

## Generate isolated target graphs

With the backend dependencies installed, `python scripts/lower_onnx.py "$demo/channels.onnx" "$demo/target"` preserves the original positive static tensor shape. It emits a direct graph when equivalent and a corrected graph otherwise. [Use `--fit`](Fit.md) to try alternative parameters before adding operations. The [TOSA example](../examples/tosa/README.md) explains the graph, output manifest, validation steps and proof boundary.

## Run three independent implementations

On Linux x86-64 with CPython 3.13, in the same environment,

```sh
python -m pip install --only-binary=:all: -r requirements-backends.txt
./scripts/check-backends.sh
python scripts/compare_backends.py --model "$demo/channels.onnx" --export "$demo/graphs"
```

The comparison program runs isolated versions of the extracted edges on all input codes. It uses ONNX ReferenceEvaluator, ONNX Runtime's CPU provider with optimizations disabled and enabled, and the [TOSA reference model](https://pypi.org/project/tosa-tools/) on actual serialized RESCALE graphs. A graph must return `TOSA_VALID` and each implementation must agree with its corresponding Lean column. Expected differences between the two standards do not fail this differential test. Use `inspect_onnx.py` to reject such a direct lowering.

The export directory contains an isolated `source.onnx`, a `target.tosa` for the **uncorrected** lowering, a `repaired.tosa` with the input mask, the signed-byte input, all observed outputs as NumPy arrays, and the JSON scan. Inspect the serialized target using the installed translator.

```sh
tosa-translate --deserialize "$demo/graphs/edge_0/repaired.tosa"
```

The pinned TOSA serializer understands 1.1.0 draft. The test explicitly targets 1.0.2 and checks its version. The tool may print a backward-compatibility warning.

## Coverage and rejection rules

- Default-domain opset 23, explicit INT8 zero points, FLOAT scales and intermediate values. Static tensor-valued Constant nodes and non-overridable initializers are accepted.
- Scalar or last-axis vector parameters. For vectors the input rank must be at least two with a known final dimension, and all channels must share each zero point. Scalar parameters can be broadcast against a vector.
- The exact scale ratio must admit a positive signed-int32 multiplier and a TOSA shift legal on all 256 inputs. The extractor takes the largest such shift. Each scale and each nonzero intermediate product and quotient must be exactly representable as a normal binary32 number. The Python extractor checks the rational significand and exponent for every input.
- Blocked quantization, external initializers, dynamic scales, float16, non-dyadic ratios such as 1/3 and inexact intermediates are rejected. Nested graphs and indirect paths are outside the scan. The Lean proofs do not verify IEEE-754 implementations, reciprocal approximations, model parsing or the correctness of graph rewrites elsewhere.
