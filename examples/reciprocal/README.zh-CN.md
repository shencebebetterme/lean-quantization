# Qwen 改动 102 个权重字节后，1,967 道题改选

[English 与完整复现命令](README.md#replay) · [原始坐标和哈希](evidence/ov.json) · [Lean 舍入证明](HalfPeak.lean) · [四组推理记录](evidence/answers.json)

固定 Qwen2.5-0.5B-Instruct 的 168 个投影、量化尺度和解码器，只改变权重转换的计算方式。在 357,826,560 个投影权重中，最少的一组只改变了 **102 个字节**，每处相差一个 INT8 编码。3,548 道 ARC 题中 **1,967** 道改选。16 字节查表配合原始 BF16 权重扫描，能把三份转换结果都恢复到与发布文件逐字节相同。

| 权重转换 | 改动字节 | 涉及矩阵 | 首词元变化 / 128 | 序列变化 / 128 | ARC 改选 | 对变错 / 错变对 / 另一错误 | 答对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 发布图，直接 binary32 除法复现 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 1,200 |
| 常量尺度 Divide | 102 | 18 | 84 | 121 | 1,967 | 591 / 522 / 854 | 1,131 |
| 常量尺度 QuantizeLinear | 240 | 31 | 85 | 117 | 1,959 | 562 / 567 / 830 | 1,205 |
| 输入尺度 QuantizeLinear | 116 | 11 | 83 | 123 | 1,945 | 567 / 550 / 828 | 1,183 |

常量尺度 QuantizeLinear 总共多答对 5 道，同时丢掉原先答对的 562 道。自由生成仅比较序列是否一致，不评价文本质量。四组都答出了法国首都是巴黎。

## 哪个环节发生了变化

1. [权重对照](weights.py)固定 BF16 源和发布的 INT8 文件，对每个矩阵转置并核对尺度。直接用 binary32 除法再按最近偶数舍入可复现发布图的全部投影字节。
2. 只用 OpenVINO 2026.5.1 CPU 编译[权重转换](graphs.py)，单线程、f32 提示。两种尺度绑定下的 Divide 和显式乘倒数均得到相同的 102 处改动。这只描述输出。另测 [ORT 1.24.4 和 1.32.0](evidence/ort.json)，两版的 Divide 和 QuantizeLinear 都与发布权重相同。显式乘倒数在关闭优化或禁用 DivMulFusion 时产生 102 处变化，全优化时为 0。
3. [重建并推理](decoder.py)先核对整条权重流，再按坐标回填原图。所有解码均用原版 ORT 1.24.4、AMD EPYC 9654、4 线程、关闭图优化。[128 个请求](../qwen/README.zh-CN.md)逐条贪心生成至多 16 个词元。[ARC 两个完整测试集](../arc/README.zh-CN.md)沿用相同的单词元选择协议。
4. [逐题检查](answers.py)通过 Lean 程序从每组 539,068,928 个末位置分数中重新提取选项。三个 `.bin` 各保留 3,548 对记录，每对 44 字节。通用证明中 `recode` 表示发布图，`raw` 表示转换图。Lean 内核、leanchecker 和 Nanoda 检查了选项胜者、改选位置和分差界。生成的首选词元通过编译后的 Lean 程序核对。解析、图执行、原始分数与文件哈希仍依赖外部测量。

## 如何修复并复核

所有差异的源值绝对值都是矩阵绝对峰值的一半。用 `m = 128 + f` 表示归一化后的 BF16 有效数，先算 `s = RN32(m/127)`，再算 `RN32((m/2)/s)`。[Lean](HalfPeak.lean)证明全部 128 种有效数的两个浮点步骤各有唯一最近的有限 binary32 表示，并核对正负两种整数输出。`m` 落在 143–149、175–179、207–209 时取幅值 63，其余取 64。

[修复器](repair.py)以整数方式扫描原始 BF16，在 1,075 个半峰位置中有 130 处需要幅值 63。16 字节仅指查找表。程序需要源文件，输出前强制校验发布摘要。四组结果均用 `cmp` 比较了完整的 512,096,557 字节，包括原图的零改动对照。任意模型、任意指数和后端不会自动获得这份文件级保证。

在仓库根目录执行以下命令，无需下载权重。把最后一行的 `reciprocal` 文件名换为 `constant.bin` 或 `dynamic.bin` 可检查另外两组。

```sh
python3 -S examples/reciprocal/check.py
lake --wfail build Quantization.DivMulFloat Quantization.Rounding
lake env lean -DwarningAsError=true examples/reciprocal/HalfPeak.lean
python3 examples/arc/prove.py examples/reciprocal/evidence/reciprocal.bin
```

[AI2 ARC 来源及说明](../arc/README.md#attribution-and-scope)。由原标签、模型分数和预测加工而成的 ARC 数据按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。[生成请求来源](../qwen/README.md)含 BANKING77。仓库不含原始权重及问题正文。
