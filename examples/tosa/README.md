# Emit a corrected TOSA graph

A single signed int8 RESCALE at scale ratio 1/2 changes 64 output codes. The [generated TOSA MLIR](half.mlir) restores all of them with nine non-constant operations. The [generated proof](Half.lean) checks the scalar data path in Lean.

## Reproduce the files

From the repository root, using CPython 3.13 on Linux x86-64,

```sh
lake build
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-backends.txt
demo=$(mktemp -d)
python scripts/make_example.py "$demo/source.onnx"
python scripts/lower_onnx.py "$demo/source.onnx" "$demo/target"
lake env lean "$demo/target/Proof.lean"
```

The output is a new directory with a `manifest.json`, `Proof.lean`, and one `edge_N.tosa` plus validated `edge_N.mlir` per eligible top-level edge. The FlatBuffers are isolated operators with their original positive static tensor shapes. Use the manifest's input and output tensor names to reconnect each subgraph in your compiler. The converter leaves the input model untouched and does not reconstruct unrelated nodes.

The converter preserves the exact parameter ratio by default. Pass [`--fit`](../../docs/Fit.md) to allow per-channel retuning before using extra operations.

| Lowering | Selection | Non-constant operations |
|---|---|---:|
| `direct_rescale` | All 256 signed codes match on every channel | 1 |
| `retuned_rescale` | With `--fit`, each failing channel admits an equivalent positive multiplier and shift | 1 |
| `input_mask_repair` | A code differs and retuning is disabled or infeasible | 9 |

The manifest's `status` describes the **uncorrected** substitution. A `mismatch` triggers retuning or the repair. The command returns 0 only after replaying the Lean file and checking every graph with `tosa-translate` and `tosa-opt` targeting the TOSA 1.0 PRO-INT profile. It returns 2 on failed validation or unsupported input. See [the extraction rules](../../docs/ONNX.md#coverage-and-rejection-rules) for scope.

## Why the repair is practical

The 64-bit multiply is internal to RESCALE. Recomputing it as a second TOSA tensor is unnecessary. Reduce the exact scale ratio to `a / 2^e`. For an integer ratio there is no tie. When `e > 8` the smallest nonzero magnitude that can hit a tie exceeds the separation of two signed bytes. For `1 ≤ e ≤ 8` the numerator is odd. The following per-channel constants suffice.

```text
mask    = (1 << (e + 1)) - 1
residue = (input_zero_point + (1 << (e - 1)) * (a mod 4)) & mask
```

The mask uses at most nine bits. A disabled channel uses mask 0 and residue 1. In the half-scale example, `mask = 3` and `residue = 1`. The [general Lean proof](../../Quantization/MaskPlan.lean) derives this from odd multiplication modulo four and proves the complete signed-byte computation.

1. Produce a signed int32 RESCALE result with output zero point 0.
2. Sign-extend the original input, take BITWISE_AND with the mask and compare it to the residue using EQUAL.
3. SELECT between `output_zero_point - 1` and `output_zero_point`. ADD the selected int32 bias to the wide RESCALE result.
4. Saturate with MINIMUM and MAXIMUM before the final CAST to int8. [TOSA 1.0.2 §2.4.1](https://www.mlplatform.org/tosa/tosa_spec_1_0_2.html) excludes signed int32 CLAMP.

The added operations trade graph size for byte equality. The operator count excludes constants and says nothing about latency, fusion or device support. The mathematical proof covers the selected scalar arithmetic and mask values. The Python extractor, serializer, MLIR validator and any downstream backend are tested boundaries.

## Check the actual FlatBuffers

```sh
python scripts/compare_backends.py --model "$demo/source.onnx" --export "$demo/oracles"
```

This runs the ONNX reference evaluator and two ONNX Runtime optimization settings. It also executes both TOSA graphs in the Arm reference model on all signed input codes. The direct result disagrees on 64. The repaired result agrees on all 256. A separate test in [lowering.py](../../tests/lowering.py) runs the emitted graphs of a rank-four model with two consumers of the same dequantized tensor, checking the direct and repaired paths side by side.
