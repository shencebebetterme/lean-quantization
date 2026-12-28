# Qwen2.5 只关两条 ORT 融合规则就能恢复全部末位置分数

[English](PASSES.md) · [完整记录](evidence/passes-1.24.4/policies.json) · [Lean 见证](Policy.lean)

在 AMD EPYC 9654 上固定同一个 512,096,557 字节的 Qwen2.5-0.5B-Instruct INT8 模型，
只改变 ORT 1.24.4 的图优化策略。按[相同协议](README.zh-CN.md)完成 3,548 道 ARC 题，
答对数从 **1,200 变为 1,196**。但逐题看，**1,860** 题改选，其中 550 题由对变错，
546 题由错变对，764 题从一个错误答案换到另一个。

保留 `ORT_ENABLE_ALL`，只向 `InferenceSession` 传入
`disabled_optimizers={"DivMulFusion", "MatMulScaleFusion"}`，
能在该实验中逐字节恢复全部 539,068,928 个末位置词表分数。
[完整 Python 配置](PASSES.md)同时固定单路并行度与线程数。在其他机器、版本和模型上需要复测。

## 最小性范围

分别开关 `DivMulFusion`（D）、`MatMulScaleFusion`（S）与
`SimplifiedLayerNormFusion`（N）。其余规则维持开启。按与关闭所有优化的参考图相比，
末位置词表中是否有一个 binary32 字不同来判定。

| 关闭的规则 | 不同的分数字 | 改选 | 答对 | 新增错误 | 纠错 | 错到另一错 |
|---|---:|---:|---:|---:|---:|---:|
| 无 | 539,068,888 | 1,860 | 1,196 | 550 | 546 | 764 |
| N | 538,844,120 | 1,746 | 1,168 | 520 | 488 | 738 |
| S | 539,068,864 | 1,628 | 1,238 | 458 | 496 | 674 |
| D | 538,255,023 | 1,725 | 1,182 | 513 | 495 | 717 |
| N + S | 535,670,803 | 1,161 | 1,171 | 350 | 321 | 490 |
| N + D | 538,255,023 | 1,725 | 1,182 | 513 | 495 | 717 |
| **S + D** | **0** | **0** | **1,200** | **0** | **0** | **0** |
| N + S + D | 0 | 0 | 1,200 | 0 | 0 | 0 |

在这 8 种配置内，S + D 是唯一最小解。只关 S 虽然答对数更高，但 1,628 题的选择已经改变。
完整重排模型和混合 INT8/UINT8 模型也在 S + D 下逐字节恢复了相同的全词表分数。

从导出的图可见，49 个除法的分子都是浮点标量 1，分母都是平方根。
[整数截断和广播形状问题](../divmul/README.zh-CN.md)均不适用于此处。
默认优化生成 48 个 SimplifiedLayerNormalization 与 24 个 FusedMatMul。
关掉 D 也阻止了这 48 个归一化融合。关闭 S 和 D 后，节点仍从 3,267 减到 2,598，
保留 48 个 DynamicQuantizeMatMul 和 118 个 MatMulIntegerToFloat。
[图核验程序](policy_graph.py)复核了全部 168 处投影的激活来源、权重、尺度、零点和通道顺序。
实验能归因到开关组合，尚不能给每个改选定位唯一的浮点指令。

## 无模型复核

```sh
python3 -S examples/arc/policy.py
lake --wfail build Quantization.Choice
lake env lean -DwarningAsError=true examples/arc/Policy.lean
python3 examples/arc/prove.py examples/arc/evidence/passes-1.24.4/stock-on.bin
```

6 个不同的候选分数文件覆盖所有策略和对照，采用[相同的 44 字节记录格式](README.zh-CN.md)。
共用的字段 `recode/raw` 在这里分别表示关闭优化的原始图和待比较策略。
[离线程序](policy.py)重算分数、决策字节的摘要和逐题迁移，还核对 [Lean 文件](Policy.lean)中的每一个字面量。
[完整证明记录](evidence/passes-1.24.4/proofs.json)包括 Lean 内核、leanchecker、Nanoda 和定理陈述回读。

从完整结果中选出两道能区分配置的诊断题。Challenge 第 616 行（`TIMSS_2003_4_pg82`）
和 Easy 第 2301 行（`Mercury_7176103`）的标准答案都是 A。
关闭优化时分别选 A 和 B。6 个未通过的配置都选 C 和 A，另外 2 个继续选 A 和 B。
两种情况都只答对一题。定理 `robust` 证明每个候选分数独立变化 ±1/4 也无法改变上述判定。
`minimum` 证明这两题上的唯一最小配置。

[重新实测的命令](PASSES.md#repeat-the-experiment)需要在本地暂存模型和末位置全词表分数。
9 个原始图配置约需 25 GB。加 `--controls` 运行全部 16 组。
Lean 从捕获的候选分数证明每题决策和扰动界。完整词表比较和模型来源需用实际推理复核。
ARC 派生记录和示例按[原数据归属和 CC BY-SA 条款](README.md)提供。
