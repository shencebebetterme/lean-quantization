# Verify the integer part of a quantized matrix product

A packed kernel can reuse the activation sum across output columns and the
weight sum across batches. For one row and column, define

```text
P = sum(B) - K*bz
D = sum(A*B) - bz*sum(A)
Y = D + (bias - az*P)
```

The theorem proves that this schedule gives
`sum((A-az)*(B-bz)) + bias` for every permitted input. With dynamic
quantization only `P` is precomputed. The bias term still depends on
the runtime activation zero point. Both byte types are independent.

## Run on a model

From the repo root, build with `lake build`. An environment with
`pip install -r requirements-model.txt` suffices. The tool never runs the model.

```sh
python scripts/linear.py onnx model.onnx evidence --all --max-k 64
python scripts/linear.py verify model.onnx evidence
lake env lean -DwarningAsError=true evidence/Proof.lean
```

Alternatively, select one projection with `--node NAME` or `--output NAME`
in place of `--all`. Each run needs a fresh destination. `--all` selects
the three supported top-level operator kinds. It deliberately does not
traverse graph attributes or expand functions. A selected unsupported
node fails the run.

**Only provide a K bound that holds at deployment.** If either operand
fixes K, that dimension is used regardless of `--max-k`. Otherwise the
flag is a caller assumption, for example `1 ≤ K ≤ 64` for bounded
attention lengths. It is required for an unknown K. N must be positive.
Arbitrary batch slices are allowed, each with its own B. The front end
does not prove symbolic shapes, runtime lengths or batch broadcasting.

The generated `Proof.lean` contains numerical descriptors, one theorem per
node and the aggregate `LinearAudit.checked` when every entry passes.
`report.json` associates them with tensor names and operator indices.
`verify` regenerates the evidence from the source for the **recorded
request** and compares it byte-for-byte, excluding the compiler log.
Check that the recorded selector and dynamic bounds match the deployment.
Verification compiles fresh numerical certificates, never the supplied Lean
text. Replay an externally supplied directory this way before opening code.

## Feed normalized weights directly

This example is independent of the ONNX parser.

```sh
work=$(mktemp -d)
python - "$work" <<'PY'
from pathlib import Path
import sys
d = Path(sys.argv[1])
(d/'W.bin').write_bytes(bytes([253, 10, 7, 10, 4, 1]))
(d/'spec.json').write_text('''{"k":3,"n":2,"activation":"u8","weight":"s8",
 "weights":"W.bin","az":null,"bz":[-3,1],"bias":[5,-7]}''')
PY
python scripts/linear.py raw "$work/spec.json" "$work/audit"
cat "$work/audit/columns/0.csv"
```

The binary stores exactly K×N bytes, K first, in row-major order.
Signed values use two's complement. `az` is one code or JSON `null` for
the whole type range. `bz` and `bias` are integers or length-N arrays.
The bias is signed i32 in the units of the integer dot. Use zero when absent.

## What is checked

* [Kernel.lean](../Quantization/Linear/Kernel.lean) proves compensation
  and the i32 modular identity for every permutation of paired lanes.
  It permits ragged tiles. Moving one operand independently is invalid.
* [Bounds.lean](../Quantization/Linear/Bounds.lean) checks a sufficient bound
  `K × span(A) × span(B)`, with each span covering both raw and centered
  codes. It covers all signed i32 partials of any subset with multiplicity,
  including products, row sums, packed column sums, both compensations,
  the adjusted dot, folded bias and biased result. The bias is applied once
  after reducing the tiles. There is no intermediate i16 saturation step.
* [Matrix.lean](../Quantization/Linear/Matrix.lean) lifts this proof to
  arbitrary byte matrices, row-dependent activation zero points,
  column-dependent weight zero points and biases. The reference uses
  unbounded integers. The deployed expression uses `BitVec 32`.
* [Certificate.lean](../Quantization/Linear/Certificate.lean) checks the
  descriptors. These proofs cover **all** byte weights in the specified
  types, including unseen runtime B. They do not rely on Python computing
  the right column sums. If both B and its zero points are constant,
  `columns/*.csv` records the actual sums and sign-based output bounds
  for independent inspection.

Exit 0 means all selected descriptors have proofs. Exit 1 means a bound
failed. A failed sufficient bound alone is inconclusive. Exit 2 indicates
unsupported input, replay mismatch or tool error. Use
`python tests/linear_models.py` with `requirements-backends.txt` for
separate ONNX Runtime CPU tests and negative replay cases.

## Front-end scope

* [MatMulInteger-10](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html)
  uses the integer output. An absent zero point defaults to zero.
  An initializer that is also a graph input is treated as variable.
* [QLinearMatMul-10/21](https://onnx.ai/onnx/operators/onnx__QLinearMatMul.html)
  contributes the centered dot before scaling. The extractor requires
  explicit matching zero points and positive finite constant FLOAT scales.
* [com.microsoft QGemm-1](https://github.com/microsoft/onnxruntime/blob/v1.24.4/docs/ContribOperators.md#com.microsoft.QGemm)
  supports rank-two operands, transposes, alpha=1, explicit zero points
  and a constant scalar or per-column INT32 bias. Its scale and units
  remain model-side assumptions.
* All inputs are self-contained. A and B have rank at least two, constant
  B has rank two, and each is independently u8 or s8. Zero points can be
  scalar or a one-element vector. Rank-two operands also allow vectors
  indexed by a known M for A or N for B, with QGemm A restricted to a scalar.

The ONNX parser, extraction, hashes and CSV writer are outside the Lean
kernel. No theorem equates the floating-point scales or a specific CPU
kernel with the integer model. In particular an x86 pairwise saturating
multiply-add needs its own check.

## 中文速览

在仓库根运行 `lake build`，安装 `requirements-model.txt` 后，用上面的
`onnx` 命令审计整图，或通过 `--node`、`--output` 单独选择投影。
`--max-k` 仅约束无法静态推导的归约长度，部署端须保证实际长度不超界。
`raw` 可直接读取按 K×N 行主序保存的字节权重。

证书针对所有合规激活与权重证明逐行逐列的零点补偿、分块重排及 i32
部分和安全。动态激活零点仍要在运行时乘列和。对 QLinearMatMul 和
QGemm，证明范围截至整数累加与可选整数偏置。浮点缩放、模型解析、
实际硬件上的窄位饱和及 CSV 统计另行验证。退出码 0 表示全部通过，
1 表示充分条件不足，2 表示输入不支持、工具异常或重放不匹配。
