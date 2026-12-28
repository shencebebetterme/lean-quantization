# Check one model before deploying a U8×S8 dot kernel

Install `requirements-model.txt` from the repository root (Python 3.13). No weights
leave the machine. These commands use only NumPy and ONNX.

```sh
python examples/avx2/guard.py inspect model.onnx > sites.json
python examples/avx2/guard.py check model.onnx
python examples/avx2/guard.py repair model.onnx --pass recode --candidate fixed.onnx
python examples/avx2/guard.py verify model.onnx --pass recode --candidate fixed.onnx
```

`check` returns 0 when all inspected pairs pass, 1 when at least one fails, and
2 on unsupported input or failure. `inspect` returns 0 for a completed scan even
when it finds a witness. The result covers the constant signed weights only.
Read `runtime_rhs_outside_scope` before making a deployment decision. Runtime
right-hand sides require a separate analysis. The pass refuses graphs without
a static site, incompatible static sites, functions, nested graphs, overridable
initializers and external tensors. The supported tiles have 4 | K, K ≤ 16384,
16 | N, a per-tensor U8 activation zero point, and zero S8 weight zero points.
The standard ONNX opset must be at least 10. Rewriting also requires inferred
activation rank ≥ 2. The activation split requires opset 14 or later.

For rows paired along K, let `b,c` be two signed bytes for one output channel.
An adjacent-pair saturating implementation preserves every possible unsigned
activation pair iff `-128 ≤ b+c ≤ 128`. When this fails, put 255 on the offending
pair and zero elsewhere. This gives an actual counterexample for the dot
operator. A particular upstream network may never emit that activation.
`error_min` and `error_max` are the extreme differences across columns of that
layer, implementation minus reference, allowing a free U8 row for each extremum.
See [the pair theorem](../../Quantization/Pair/Scalar.lean) and
[the full-column construction](../../Quantization/Pair/Column.lean).

## Standard ONNX choices

| Pass | What it changes | Deployment check |
| --- | --- | --- |
| `recode` | Add 128 to B and its zero point. Preserve the original scales. | Confirm the backend implements U8×U8 without the pairwise loss. |
| `halves` | `lo = min(A,128)`, `hi = A−lo`. Add two dots. Only the first uses the original activation zero point. | The halves are safe under any row pairing. Inspect the optimized graph for re-fusion. |
| `residual` | Move the signed excess outside [−128,128] from the odd weight to a separate matrix. Sum two dots. | The backend must preserve adjacent K pairs. The dense ONNX residual takes extra space. |

`repair` exclusively creates the destination. `verify` regenerates the prescribed
rewrite and checks byte equality, including untouched graph structure, using
the same pinned serializer. A different serialization also fails this check.
The script is an engineering check. The Lean library proves the numerical
transformations under their contracts. The restricted Python parser, model
provenance, backend selection and floating-point graph remain separate
validation tasks. A U8 model independently requantized from floating-point
weights can change the decision even when both integer kernels are exact.

The AVX2 plugin in this folder supplies controlled experimental paths and is
unnecessary for the three standard graph rewrites. Never deploy the `PairRaw`
negative control on an unverified input domain.
