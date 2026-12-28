# A two-node ONNX rewrite can change the winner or the output rank

[中文版](README.zh-CN.md) · [Run a 2-element example](repro.py) · [Lean](../../Quantization/DivMul.lean) · [Recorded wheels](evidence/wheels.json)

[Local fix and native regression results](NATIVE.md) · [Measured guarded build](evidence/guarded.json)

The CPU optimizer in **13 sampled ONNX Runtime releases** replaced
`Mul(Div(1,d),x)` with `Div(x,d)`. Two inputs suffice to make a strict
classification decision change. No rounding tie, zero divisor,
overflow, model download or unusual instruction set is involved.

| Inputs | ONNX reference / ORT off | ORT basic / all | All except `DivMulFusion` |
|---|---|---|---|
| INT32, `x=[1,5], d=[1,2]` | `[1,0]`, index **0** | `[1,2]`, index **1** | `[1,0]`, index **0** |
| FLOAT, `one.shape=[1,1,1]`, `x=[4,8], d=[2,4]` | `[[[2,2]]]` | `[2,2]` | `[[[2,2]]]` |
| FLOAT, scalar one, `x=5, d=3` | `0x3fd55556` | `0x3fd55555` | `0x3fd55556` |

The first two rows change an integer result or a tensor shape. The last is
a separate numerical reproducibility question about reassociating binary32
operations. The [real Qwen experiments](../arc/) study execution policies
on a decoder. These tiny graphs do not establish the cause of any model change.

## Reproduce in one minute

Run from the repository root. The first command recomputes the exhaustive
integer result and checks captured fingerprints with only Python 3.10+.
The rest use an isolated CPython 3.13 environment on Linux x86-64.

```sh
python3 examples/divmul/check.py
python3 -m venv .work/divenv
. .work/divenv/bin/activate
python -m pip install --only-binary=:all: -r examples/divmul/requirements.txt
python examples/divmul/repro.py --keep .work/div-repro
python examples/divmul/survey.py --expect affected
```

`repro.py` writes the original models, feeds and optimized graphs. Inspect
the operands as well as the operator names. The transformed numerator
is now `x`. The local workaround in the tested Python API is

```python
session = ort.InferenceSession(
    path, providers=["CPUExecutionProvider"],
    disabled_optimizers={"DivMulFusion"},
)
```

Check this on the deployed build and model. Disabling one rewrite can also
change downstream optimization opportunities. For throughput-sensitive
deployments, compare the optimized graph, decisions and latency together.

## Why the graph changed

ONNX [Div](https://onnx.ai/onnx/operators/onnx__Div.html) truncates
integer quotients toward zero. For any nonzero signed divisor, the exact condition is

$$
\operatorname{trunc}(1/d)\,x \ne \operatorname{trunc}(x/d)
\quad\Longleftrightarrow\quad 1 < |d| \le |x|.
$$

For `|d|>1` the intermediate quotient vanishes. For `d=±1` both orders
agree whenever defined. [DivMul.lean](../../Quantization/DivMul.lean)
proves `mismatch_iff`, `legal_for_all_iff`, `signed_iff` (any width ≥2,
excluding INT_MIN/−1), `decision` and `int8_sweep`. In the promoted
signed-byte grid, **32,257 of 65,280** pairs differ. This exact count describes the grid.
Production error rates depend on the application input distribution.

ONNX [multidirectional broadcasting](https://onnx.ai/onnx/repo-docs/Broadcasting.html)
aligns shapes from the right. Removing the one-element constant preserves
the output shape exactly when its rank is at most the rank of `d` or of
`x`. `Broadcast.preserves_iff` proves this, including zero-length axes on
compatible inputs. A one-element tensor can have arbitrary rank. The
[1.32.0 rule](https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/onnxruntime/core/optimizer/div_mul_fusion.cc#L19-L82)
checks its element count and explicitly accepts both signed integer types.

For `x=5,d=3` [DivMulFloat.lean](../../Quantization/DivMulFloat.lean)
proves each intermediate is strictly closer than **every other finite
binary32 encoding**. Rounding the reciprocal before multiplication
changes the nearest output by one ulp (2⁻²³). The proof uses the exact
integer decoding of the bit patterns in units of 2⁻¹⁴⁹.

## Experimental design

The [survey](survey.py) runs 232 generated graphs in four configurations
per release. It covers opsets 7, 13, 14 and 20, both Mul operand orders,
INT32/INT64, all signed-byte pairs with nonzero denominator, explicit
ArgMax, scalar and nonscalar broadcasting, and the floating-point witness.
For each session it reads the serialized graph, checks exact operands,
then checks dtype, shape and every output byte against the corresponding
expression. OFF and skip are independent controls. ONNX 1.24.0's
ReferenceEvaluator is compared with a separate integer-only oracle.

| Per release, per policy | Graphs | Changed at basic | Changed at all | Changed at off / skip |
|---|---:|---:|---:|---:|
| Signed sweeps | 16 | 16 | 16 | 0 / 0 |
| Strict ArgMax | 16 | 16 | 16 | 0 / 0 |
| Rank would drop | 56 | 56 | 56 | 0 / 0 |
| Compatible rank, exact factors | 136 | 0 | 0 | 0 / 0 |
| One-ulp witness | 8 | 8 | 8 | 0 / 0 |

The [manifest](evidence/wheels.json) lists exact wheel versions, SHA-256
digests and the shared observations. `trace_sha256` covers the ordered
input ModelProtos, exported operator/operand lists, output shapes and
output bytes. To run every wheel in temporary package directories and
compare the entire observation record, use

```sh
python examples/divmul/wheels.py --output .work/reports --cache .work/wheels
lake --wfail build Quantization
lake env leanchecker Quantization.DivMul Quantization.DivMulFloat
python3 scripts/replay.py
```

## A second compiler and a width boundary

[OpenVINO CPU 2026.5.1](evidence/ov_cpu.json) matched the unfused
reference on all 232 graphs. The observed INT64 plan contains conversions
around a `jit_avx512_i32` elementwise primitive. The CPU
[precision table](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html)
lists INT32 among its internal precisions. On nine separate boundary
inputs, five results differed from mathematical INT64 and all nine
matched the low-32-bit model. For example `x=1,d=2^34+1` returns 1
instead of 0. `Width.sweep_safe` proves the whole promoted grid survives
that narrowing. `Width.alias` proves why the wider example fails.

```sh
python -m pip install openvino==2026.5.1
python examples/divmul/ov_cpu.py --output .work/ov.json
```

These are bounded experiments on one CPU configuration. Lean proves
the stated arithmetic and shape facts. The ONNX frontend, compiler,
backend dispatch, captured runtime plan, serialization and provenance
of recorded observations remain empirical.
