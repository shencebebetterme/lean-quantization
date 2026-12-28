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

## Check the deployed column cache

```sh
python scripts/linear.py onnx model.onnx packed --all --max-k 64 --bind-columns
python scripts/linear.py verify model.onnx packed --nanoda
```

`--bind-columns` adds a concrete certificate covering each constant B with
fixed B zero points. Other projections still have the general shape proof.
The command requires at least one eligible projection and successful shape
certificates. **The output includes model weights.** Keep it private.
`--nanoda` additionally runs leanchecker, exports each aggregate theorem,
checks that it is present, and replays its dependencies with Nanoda.
The lean4export and Nanoda binaries must be available under `lake env`.

[Pack.lean](../Quantization/Linear/Pack.lean) proves that every cached
signed i32 is exactly `sum(B) - K*bz`, and that the deployed expression
using these actual words satisfies the integer contract. Columns with
different zero points are supported. The theorem covers every permitted
activation, activation zero point and integer bias.

The binary layout uses padded row width `W = 4*ceil(N/4)`. Read B as K×W
bytes and its expanded zero points as W bytes. Byte columns 0, 4, 8, …
form the first group of cache entries. The three other residue classes
follow. The four groups of little-endian i32s contain W entries in all.
For an entry with `pack.files.table.path` and logical width N, undo the
grouping with `np.fromfile(path, dtype="<i4").reshape(4,-1).T.ravel()[:N]`.

The checker avoids a kernel reduction per weight. Each residue class puts
one byte in each base-2³² digit, flipping the sign bit of signed bytes.
It folds all rows at once modulo `2^(8*W)-1`. This works because a whole
row stride becomes one and the proof excludes digit carries as well as
wrap of the whole answer. Subtracting the expanded zero points removes
the common sign offset. See [Radix.lean](../Quantization/Linear/Radix.lean)
and [PackedSums.lean](../Quantization/Linear/PackedSums.lean).
[Bytes.lean](../Quantization/Linear/Bytes.lean) proves the little-endian
reader and `Pack.Correct.fromBytes` identifies the precise byte offsets.
The theorem starts from the literal integers read into the proof. File
acquisition, the choice of buffers and the elaborator remain separate
trust boundaries. The independent kernel rechecks those literal integers.

## Add a checked integer output stage

```sh
python scripts/linear.py onnx quantized.onnx scaled --output Y --integer-output
python scripts/linear.py raw spec.json scaled-raw --ratio 1 2 s8 -3
```

This is an additional **exact rational** contract. For the ONNX form,
Python reads the stored FLOAT values and forms
`a_scale * b_scale / y_scale` as a rational, with no intermediate binary32
rounding. The flag requires at least one QLinearMatMul or quantized QGemm,
static K and N, a scalar A scale, scalar or per-column B scales and a fixed
output zero point. MatMulInteger itself has no output scaling. The raw
form supplies numerator, denominator, output code type and zero point.

[Scale.lean](../Quantization/Linear/Scale.lean) and the generated
`LinearScale.checked` in `Scale.lean` verify the exact multiplier/shift
ratio and TOSA scale32 bounds over the whole biased accumulator interval.
They prove that a signed 64-bit multiply, shift and low-bit correction,
then zero-point addition and saturation, implement nearest-even rounding
for every legal matrix and tile order. The theorem also characterizes the
visible ties if the correction is dropped. Nonrepresentable ratios and
insufficient shift headroom fail the opt-in run. This does not establish
that a floating-point implementation computes the same rounded bytes.

## Audit an S8 to U8 graph rewrite

Changing both the signed weight and its zero point by +128 keeps the
centered term unchanged. Compare two self-contained ONNX files with

```sh
python scripts/linear_recode.py original.onnx recoded.onnx comparison
python scripts/linear_recode.py original.onnx recoded.onnx comparison --verify --nanoda
```

The script selects every MatMulInteger with a signed B initializer in
the source. The target must supply matching unsigned B and B zero-point
initializers at the same node indices. A scalar or length-N zero point
is allowed, including nonzero signed offsets. It requires positive K and N,
K ≤ 33,025 and explicit fixed B zero points. A can be dynamic.
Only flat, standard-domain graphs without initializer overrides, local
functions or training metadata are supported. The Python check removes
the selected links and their otherwise unused initializers from both
models, then requires the remaining protobufs to agree.

[Recode.lean](../Quantization/Linear/Recode.lean) proves that equality
after XOR with the repeated high-bit mask is equivalent to adding 128
to **every** signed byte. `LinearRecode.checked` proves this on the saved
weight and zero-point buffers. It also proves unchanged prepacked column
sums and that both widened kernels implement the original dot, even with
different tile schedules. This addresses the integer projections. Graph
extraction, floating-point operators and runtime instruction selection
remain outside the theorem. The comparison directory contains weights.

Exit 0 means the complete recoding passed. Exit 1 saves a negative
certificate with a differing byte and index. That refutes this specific
recoding rule. It need not change a prediction. Exit 2 indicates a graph
or tool error, including changes outside the intended rewrite.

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

加 `--bind-columns` 可把静态权重与零点的实际字节绑定到预打包 i32
补偿表，每个列和都经内核验证。输出包含完整权重，注意保密。
`verify` 时加 `--nanoda` 可用独立内核再检查两组证明。

对 S8→U8 重编码，用 `scripts/linear_recode.py` 对比源图和目标图。
它核验每一项权重和零点增加 128，预打包补偿表不变，并证明新旧
分块内核产生相同的整数点积。若单字节不符，保存精确索引及反例证明。
图骨架一致性由 Python 单独校验。

`--integer-output` 额外证明精确有理数比例下，整数乘移位、半值修正、
加零点与饱和的结果满足最近偶数舍入。应用到具体浮点运行时前，
还需验证它与该精确整数语义的关系。
