# ONNX 解码器部署前检查

[English](README.md) · [最优性证明](../assignment/ORDER.zh-CN.md) · [原版 ORT 执行 Qwen3](../mlas/QWEN3.zh-CN.md)

在旧式 x86 上，U8×S8 点积可能先把相邻两项乘积之和饱和到 i16，再扩宽到 i32。只看模型名称或 INT8 标记无法决定能否直接运行。这里逐列检查实际的字节对、激活重排和外置数据，不需要校准集。

| 社区导出的 INT8 模型 | 投影数 | 有符号权重字节数 | 存在风险的配对与列组合 | 非恒等表数 | 移动位置数 |
|---|---:|---:|---:|---:|---:|
| [Qwen2.5-0.5B-Instruct](../qwen/README.zh-CN.md) | 168 | 357,826,560 | 715 | 2 | 354 |
| [Qwen3-0.6B](evidence/qwen3.json) | 196 | 440,401,920 | 2,283 | 4 | 639 |
| [Helium-1-preview-2B](evidence/helium.json) | 169 | 2,049,638,400 | 526 | 3 | 382 |
| [Granite-3.0-2B-Instruct](evidence/granite.json) | 280 | 2,432,696,320 | 0 | 0 | 0 |

在相邻配对的假设下，四份部署结果都没有剩余风险。Granite 原图即可通过。后两份模型使用外置权重。成本按各张共享表中偏离恒等排列的 K 位置数求和，每张表只计一次。消费同一份量化激活的投影整体分配给同一张表。[全局证书](../assignment/ORDER.zh-CN.md)允许对这些组做任意分配。该成本不能直接换算成访存量或耗时，稠密 Gather 仍可遍历整条向量。

## 检查本地模型

使用可信的只读输入目录，在仓库根目录运行。示例采用 Python 3.13 和仓库固定的 Lean 工具链。

```sh
python -m pip install -r requirements-model.txt
lake --wfail build qorder qserve
export MODEL=/path/to/decoder.onnx
export OUT="$PWD/.work/repaired"
python examples/deploy/check.py inspect "$MODEL" --require-all
python examples/deploy/check.py direct "$MODEL" --require-all
```

`inspect` 统计风险。只有 `direct` 成功退出，才表示覆盖的投影均能通过直接执行的检查。若存在风险，给修复版指定一个新目录。

```sh
python examples/deploy/check.py repair "$MODEL" --candidate "$OUT" --require-all
python examples/deploy/check.py verify "$MODEL" --candidate "$OUT" --require-all
```

`repair` 在检查成功后写入 `model.onnx`、相关外置文件及 `report.json`。`verify` 在临时目录中从原图重新生成，比较所有模型文件的尺寸、SHA-256，再读取候选文件中的实际操作数进行检查。即使删除候选报告，复核也应得到一致结果。两次调用请使用相同参数。可用 `--tmp DIR` 指定临时空间。

| `--method` | 处理方式 |
|---|---|
| `auto`，默认 | 原序安全的激活组保留 S8。其余组整体转 U8，无新增 Gather。 |
| `recode` | 所有权重及零点逐字节异或 128，要求后端实现精确 U8×U8。 |
| `order --plan FILE` | 保留有符号权重，离线重排行，沿最后一维收集量化激活。 |
| `hybrid --plan FILE` | 按表重排已指定的组，未指定的完整组转 U8。 |
| `direct` | 所有组必须原样通过检查。 |

[计划文件](plans/)给出节点索引和排列。工具还可读取求解器输出。所有保留行、零点、实际激活索引和目标矩阵都参与检查。

无需计划的 `auto` 模式分别保留了 [Qwen2.5 的 26/168](evidence/qwen-auto.json)、Qwen3 的 20/196 和 Helium 的 35/169 个 S8 投影。由于整个激活组采用同一种处理方式，个别单独安全的投影也会随同组其他投影一起转为 U8。

## 不依赖计划文件，直接核对两份模型

```sh
python examples/deploy/chain.py "$MODEL" "$OUT/model.onnx" --output plan-check.json
```

Qwen3 另需安装 `onnxruntime==1.24.4` 并加 `--ort-extensions`。请预留能容纳两份投影权重的私有临时目录。这里要求所有 MatMulInteger 都使用支持的静态权重。

* [Python](chain.py) 检查接口、其他常量和外置文件的剩余字节。允许改名的内联常量只能有一个消费者。工具将私有末轴 Gather 内联到对应投影。
* [qserve](../../ServingMain.lean) 按顺序比较归一化后的每个节点及其连线，要求每个投影恰好有一项记录，再检查实际操作数。[12 份通过的方案](evidence/chains.json)包括 Helium 的两个排列。按每款原模型计一次，共 12,104 个节点、813 个投影、5,280,563,200 个权重和 942,613 个零点字节。
* [Site.correct](../../Quantization/Deployment.lean) 同时处理有符号配对和 U8 分块执行。[generate_eq](../../Quantization/Serving.lean) 允许每步动态改变批量大小、激活与零点。**其余计算和采样起始状态相同**时，任意生成长度下的输出、提前停止和最终缓存都一致。[双投影反例](../../tests/Serving.lean)演示放行危险顺序后分支如何改变。

通用定理由内核复核。大型实例使用编译后的 Lean 检查。文件解析、图归一化、输入输出与实际后端另行验证。浮点表达式因优化而变化时可能超出定理条件，请参照[编译优化实验](../onednn/README.zh-CN.md)做部署前对照。

## 哪些情况无法共用一张重排表

对于有符号权重 `b` 和 `c`，任意两个 U8 激活的乘积和都能精确存入 i16，当且仅当 `−128 ≤ b + c ≤ 128`。证明包括零点补偿、i32 累加和扩宽后任意归约顺序。如果某处违反此式，对于任意给定的合法激活零点，都能构造仅在两个位置取 255、其余取 0 的输入，区分这两种计算。

- Qwen3 的 K = 1024，共 140 个矩阵。第 271 行的 1,023 个候选搭档各自至少在一列失败。
- Helium 的 K = 2560，共 145 个矩阵。第 1278 行的 2,559 个候选搭档也全部失败。最初的三表方案移动 387 个位置，新方案只需 382 个。主表原有 372 对存在风险，但至少要移动 373 个位置。

[无解定理](../../Quantization/Pair/Isolated.lean)证明任何排列都必须给指定行找一个搭档。每个搭档使用 6 字节记录，包含两个有符号权重和列号。编译后的 Lean 检查器把证书与实际矩阵逐项比对。`leanchecker` 与 Nanoda 复核本地实例定理，证明满足这些字节约束的矩阵没有可行的共享排列。[重排证明](../../Quantization/Pair/Order.lean)覆盖候选字节和索引。[重编码证明](../../Quantization/Pair/ByteShift.lean)处理同时平移权重和零点的完整点积。

## 复现实验

安装[独立证明检查工具](../../README.zh-CN.md)。以下命令在全新目录中使用[固定输入](assets.json)，流式校验文件大小与 SHA-256，不执行远端代码。

```sh
python -m pip install -r examples/avx2/requirements.txt
export CACHE="$PWD/.work/avx2/cache" RUN="$PWD/.work/decoder-study"
python examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$RUN/qwen3" --controls --auto
python examples/deploy/run.py prepare helium --cache "$CACHE" --output "$RUN/helium" --controls --auto --baseline
python examples/deploy/run.py prepare granite --cache "$CACHE" --output "$RUN/granite" --controls
```

如需先缓存，换用 `fetch`，再通过 `prepare --offline` 构建。标准图位于 `perm/model.onnx`、`recode/model.onnx` 和可选的 `auto/model.onnx`。Granite 使用原始有符号图。`--baseline` 额外生成 Helium 的第一版重排。`--controls` 会生成依赖[自定义 AVX2 库](../avx2/kernel.cc)的测量图，`raw` 和 `sparse` 对照不附重排通过结论。建议串行执行时预留 45 GiB 磁盘。内存需容纳同一张表对应的原始和目标矩阵。可单独复核 Qwen3 单表无解。

```sh
python examples/deploy/check.py obstruction "$CACHE/Qwen3-0.6B-ONNX/onnx/model_int8.onnx" \
  --ort-extensions --pivot 1024 271
```

## 覆盖范围

支持 opset 13 起的扁平图。目标 `MatMulInteger` 的激活和零点来自同一个 `DynamicQuantizeLinear`。要求独占的 S8 常量矩阵和显式的全零有符号标量或逐列零点，正整数 K 至多 16,384 且为 4 的倍数，正整数 N 为 16 的倍数。拒绝子图、函数、稀疏初始值、共用权重及越界或重叠的外置张量。外置文件必须是同目录下的普通文件。动态权重列入未检查项，`--require-all` 会拒绝这类图。

默认调用 ONNX 检查器。Qwen3 的 `SimplifiedLayerNormalization` 超出这个标准模式的算子范围。使用 `--ort-extensions` 时只允许列出的微软扩展，并要求 ORT CPU 能加载模型。

证明针对按所述方式配对的投影。Protobuf 解析、提取、图构建、I/O、哈希、编译器和指令分派仍属信任边界。编译器若改变布局、融合、尺度或动态量化范围，需要重新验证。仅凭风险计数无法判断某个模型实际到达哪些激活值，也无法预测准确率。

[英文页列出三个来源版本](README.md#model-sources)。Kyutai 的 [Helium](https://huggingface.co/kyutai/helium-1-preview-2b) 采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。示例会在本地重排或重编码量化张量，仓库只提供测量、索引表和工具。请遵守各模型的使用条款，在本地保管权重、改写图和包含权重的临时证明。
