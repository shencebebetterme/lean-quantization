# 两个 ONNX 节点就能改变分类结果或输出形状

[English](README.md) · [可运行反例](repro.py) · [Lean 证明](../../Quantization/DivMul.lean) · [版本及实测记录](evidence/wheels.json)

[本地修正及原生测试](NATIVE.md) · [修正后记录](evidence/guarded.json)

本地编译 ORT 1.32.0 的[补丁](guard.patch)后，整数和形状变化均为零，144 张仍可融合的浮点图全部融合。
其中 8 张的 1 ULP 差异仍保留。6 个专项测试通过，完整 `onnxruntime_test_all` 在
2,943 项中通过 2,898 项，跳过 45 项。补丁仅供本地复核，未向上游提交。
在下面的虚拟环境中安装 `cmake==3.31.10 ninja==1.13.2 setuptools wheel`，
运行 `examples/divmul/build.sh .work/ort-rebuild` 可从新的源码目录重放。

在选测的 **13 个 ONNX Runtime 发布版**中，CPU 优化器把
`Mul(Div(1,d),x)` 改成 `Div(x,d)`。只要两个整数就能让严格获胜的类别改变。
反例没有平局、除零和溢出，也不需要下载模型。

| 输入 | ONNX 参考执行与关闭优化 | Basic 或 All | All 只关 `DivMulFusion` |
|---|---|---|---|
| INT32，`x=[1,5], d=[1,2]` | `[1,0]`，类别 **0** | `[1,2]`，类别 **1** | `[1,0]`，类别 **0** |
| FLOAT，常量 1 的形状为 `[1,1,1]`，`x=[4,8], d=[2,4]` | `[[[2,2]]]` | `[2,2]` | `[[[2,2]]]` |
| FLOAT，常量 1 为标量，`x=5, d=3` | `0x3fd55556` | `0x3fd55555` | `0x3fd55556` |

第三行讨论浮点重排时的逐位可复现性，与前两行的整数或形状变化分开。
[真实模型实验](../arc/README.zh-CN.md)比较 Qwen 的执行策略，微型反例本身不能说明模型变化的原因。

## 在本地复现

从仓库根目录运行。第一条命令只需要 Python 3.10 以上的标准库，能独立重算枚举范围和输出摘要。
其余命令在 Linux x86-64 和 Python 3.13 环境实测。

```sh
python3 examples/divmul/check.py
python3 -m venv .work/divenv
. .work/divenv/bin/activate
python -m pip install --only-binary=:all: -r examples/divmul/requirements.txt
python examples/divmul/repro.py --keep .work/div-repro
python examples/divmul/survey.py --expect affected
```

`repro.py` 保留输入、原图和每个策略实际生成的 ONNX 图。检查优化后的 `Div`，
可以看到分子已经换成了 `x`。部署端可以先试用以下局部规避方法。

```python
session = ort.InferenceSession(
    path, providers=["CPUExecutionProvider"],
    disabled_optimizers={"DivMulFusion"},
)
```

一条规则会影响后续融合机会。上线前应在实际版本、机器和模型上同时复查优化后的图、任务决策和时延。

## 哪些输入会改变

ONNX [Div 规范](https://onnx.ai/onnx/operators/onnx__Div.html)规定整数除法向零截断。
当 `|d|>1` 时，乘法前的整数商已经变为零。对任意非零有符号整数除数都有

$$
\operatorname{trunc}(1/d)\,x \ne \operatorname{trunc}(x/d)
\quad\Longleftrightarrow\quad 1 < |d| \le |x|.
$$

[DivMul.lean](../../Quantization/DivMul.lean) 给出充要条件 `mismatch_iff`、
任意输入均安全的条件 `legal_for_all_iff`、2 位及以上有符号字的 `signed_iff`
（排除 INT_MIN/−1），以及严格改变决策的 `decision`。
`int8_sweep` 证明，提升到 INT32 或 INT64 的 65,280 组合法有符号字节输入中，
恰有 **32,257** 组改变。这是给定输入域中的精确计数，无法据此估计生产环境的出错概率。

[多向广播](https://onnx.ai/onnx/repo-docs/Broadcasting.html)从右侧对齐维度。
只有当常量的秩不超过 `x` 或 `d` 中至少一者的秩，移除常量才保持输出形状。
`Broadcast.preserves_iff` 在可广播条件下证明了这一点，也涵盖长度为 0 的轴。
[ORT 1.32.0 实现](https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/onnxruntime/core/optimizer/div_mul_fusion.cc#L19-L82)
检查元素总数为 1，且显式接受 INT32 和 INT64。元素总数为 1 的常量可以有任意多的轴。

浮点部分由 [DivMulFloat.lean](../../Quantization/DivMulFloat.lean) 证明。
把分数统一表示为 `2⁻¹⁴⁹` 的整数倍后，每一步选出的值都比其余任意有限 binary32 编码严格更接近精确值。
先舍入倒数再乘 5 会改变 1 ULP，即 `2⁻²³`。

## 逐版测试

每版对 232 张图运行 4 种策略。覆盖 opset 7、13、14 和 20，乘法的两种操作数顺序，
两种有符号整数宽度、全部字节组合、ArgMax、不同秩的广播和浮点例。
[测试程序](survey.py) 从序列化的优化图读取实际操作数，再核验运行结果的类型、形状和每一个字节。
另用独立的纯整数算法交叉检查 ONNX 1.24.0 的参考执行器。

| 每个版本、每种策略 | 图数 | Basic 改变 | All 改变 | 关闭优化 / 只关该规则 |
|---|---:|---:|---:|---:|
| 有符号整数枚举 | 16 | 16 | 16 | 0 / 0 |
| 无平局的 ArgMax | 16 | 16 | 16 | 0 / 0 |
| 常量引入额外维度 | 56 | 56 | 56 | 0 / 0 |
| 兼容形状和可精确除法 | 136 | 0 | 0 | 0 / 0 |
| 1 ULP 浮点差异 | 8 | 8 | 8 | 0 / 0 |

[版本记录](evidence/wheels.json)列出每个安装包的版本和 SHA-256 值，保留它们相同的观察结果。
`trace_sha256` 覆盖按次序输入的原图、优化后的算子和操作数、输出形状以及全部输出字节。

```sh
python examples/divmul/wheels.py --output .work/reports --cache .work/wheels
lake --wfail build Quantization
lake env leanchecker Quantization.DivMul Quantization.DivMulFloat
python3 scripts/replay.py
```

## 换用另一套编译器

[OpenVINO CPU 2026.5.1](evidence/ov_cpu.json) 在同样的 232 张图上与未融合参考输出完全一致。
INT64 图的运行计划显示内部执行 `jit_avx512_i32`，两侧有转换。
[官方精度表](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html)
列明支持的内部精度包含 INT32。单独扩大数值范围，9 个样例有 5 个与 INT64 数学结果不同，
全部 9 个符合低 32 位模型。例如 `x=1,d=2^34+1` 的结果从 0 变成 1。
`Width.sweep_safe` 证明上述小整数枚举域内的缩窄安全，`Width.alias` 则证明这一更大输入会改变。

```sh
python -m pip install openvino==2026.5.1
python examples/divmul/ov_cpu.py --output .work/ov.json
```

Lean 证明的是上述数值和形状语义。模型导入、编译器实现、运行时调度、序列化与实测记录的来源仍需独立验证。
