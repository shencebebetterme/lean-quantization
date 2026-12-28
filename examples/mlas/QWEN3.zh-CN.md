# 在原版 ORT CPU 执行提供程序上运行 Qwen3-0.6B

[English](QWEN3.md) · [Qwen2.5](QWEN.zh-CN.md) · [ARC 选项](ARC.zh-CN.md) · [环境配置](README.zh-CN.md#复现)

在模拟的 Haswell-v2 CPU 上，[公开发布的 INT8 Qwen3 图](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/blob/79346d370dfae34801d26993fda9ae2372900fd0/onnx/model_int8.onnx)
与两种修正图都回答 “The capital of France is Paris.”。生成这个回答时，原图仍有 472 个相邻对发生饱和。
重排后观测到的饱和次数降至零。WikiText 前 128 个预测中有 26 个发生变化，3 个由错改对，6 个由对变错。

## 复现

按 [Linux、Python 和 QEMU 环境配置](README.zh-CN.md#复现)准备，跳过 MiniLM 相关命令。
从仓库根目录执行，使用全新的输出目录。[准备阶段的证明](../deploy/certify.py)需在 `lake env` 下可调用
`leanchecker`、`leanexport` 和 `nanoda_bin`。准备阶段分别核对 [Qwen3 输入文件](../deploy/assets.json)
和 [WikiText-2 raw 测试集](../avx2/assets.json)。

```bash
Q3OUT="$T/qwen3"
"$PY" examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$Q3OUT"
PYTHONPATH=examples/avx2 "$PY" -c 'from pathlib import Path
import sys, assets
assets.fetch(Path(sys.argv[1]), {"wiki"})' "$CACHE"

export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$PY" examples/mlas/qwen3.py --cache "$CACHE" --output "$Q3OUT" --qemu "$QEMU" \
  --jobs 3 --wiki --optimized --audit
```

如果主机不具备参考机 AMD EPYC 9654 的 CPU 特征，请加 `--guest-only`。
只验证提示词时可省略 WikiText 下载和 `--wiki`。主要对照使用原版 ORT 1.24.4 的 CPU 执行提供程序，无需额外算子库。
每个会话设置 4 个算子内线程并禁用自旋、1 个算子间线程。基准运行关闭图优化。
如需加入 [AVX2 对照内核](../avx2/kernel.cc)，准备时加 `--controls`，复跑时加 `--custom`。
对照内核可通过 `--library PATH` 复用 Qwen2.5 已构建的库，也可在准备和复跑之间执行以下命令。

```bash
PYTHONPATH=examples/avx2 "$PY" -c 'from pathlib import Path
import sys, assets
cache, out = map(Path, sys.argv[1:])
assets.fetch(cache, {"build"})
assets.build(cache, out)' "$CACHE" "$Q3OUT"
```

包含对照内核、原生 CPU 和默认优化的完整运行记录 18 条生成轨迹，另启动 6 个会话验证导出优化图的影响。
对照图中，`raw` 保留原配对，`safe` 使用有符号重排，`sparse` 仅修正存在饱和风险的对。

[复跑脚本](qwen3.py)核对[输入和输出哈希](qwen3.json)，把报告写入 `$Q3OUT/mlas-qwen3/trace.json`。
每次调用会替换该报告。如需执行以下可选的指令跟踪，请先留存报告副本。
在开启和关闭图优化的两组实验中，QEMU 都记录了 `stock` 和 `perm` 进入 AVX2 U8×S8 指令块、
`recode` 进入 U8×U8 指令块的事件。

```bash
"$PY" examples/mlas/qwen3.py --cache "$CACHE" --output "$Q3OUT" --qemu "$QEMU" \
  --guest-only --jobs 3 --optimized --exec-trace
```

## 贪婪解码和缓存

按[发布版聊天模板](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/blob/79346d370dfae34801d26993fda9ae2372900fd0/tokenizer_config.json)
设置 `enable_thinking=False`，使用[关闭思考的模式](https://huggingface.co/Qwen/Qwen3-0.6B)。
脚本实现 `add_generation_prompt=True`、单轮用户消息、无系统提示和工具的分支。
问题为 “What is the capital of France?”，连同空思考块共 19 个输入 ID，逐一核对。
本实验明确选择贪婪解码，覆盖发布版生成配置中的默认采样选项。所有运行均生成以下 ID。

```text
785 6722 315 9625 374 12095 13 151645
```

首次推理同时送入 19 个 ID。之后的 7 步每步输入一个 token，复用 56 个形状为 `[1, 8, length, 128]` 的 FP32 缓存张量。
报告逐步记录输入和输出 ID、前五名分数以及完整 logits 和缓存的哈希。缓存按层编号依次存放，每层先键后值，
每次都检查原有前缀的位模式是否保持不变。
[qgreedy](../../Quantization/Greedy.lean) 对每个生成步骤的 151,936 个 binary32 分数检查有限性和首个最大值索引，
并核对是否在首次产生 151645 或 151643 或达到 16 个 token 时停止。

## 有符号修正图为何使用四张表

准备报告 `$Q3OUT/report.json` 核对了一个障碍。在宽度 1,024 的 140 个投影中，通道 271 **找不到安全搭档**。
其余 1,023 个通道各自在 286,720 个输出列中至少有一个不安全的见证。
[Isolated.no_exact](../../Quantization/Pair/Isolated.lean) 证明单张共享重排表无法保证对每种激活都精确。
有符号修正图为这个宽度使用两张表，另外两个宽度各一张。
[排列检查器](../../OrderMain.lean) 逐字节核对重排权重，确认重排后所有组均无不安全对。

| 宽度 | 投影数 | 原有不安全对数 | 移动位置数 | 该组下界 |
|---|---:|---:|---:|---:|
| 1,024 | 136 | 2,096 | 476 | 476 |
| 1,024 | 4 | 1 | 2 | 2 |
| 2,048 | 28 | 146 | 127 | 127 |
| 3,072 | 28 | 40 | 34 | 34 |

固定上述投影分组后，每组移动位置数均达到各自下界。另一条 `recode` 路径核对了 440,401,920 个权重和 196 个零点，
通过加 128 把有符号权重转为无符号字节。

## 生成期间的全部整数投影

`--audit` 在关闭图优化的诊断副本中额外输出 112 个激活张量、112 个零点和 196 个 int32 投影结果。
[qproj.py](qproj.py) 检查原有输出逐位不变，再从实测激活编码和权重重新计算全部 int32 单元。
每个未减零点的相邻乘积和先截到 [−32,768, 32,767]，再进行零点补偿。
同一输出单元中的多次误差可能叠加或抵消。原图共有 23 个投影发生饱和。

| 虚拟 CPU 上的图 | 已核对单元 | 饱和对数 | 净误差非零的单元 |
|---|---:|---:|---:|
| 原图，首次推理 | 6,537,216 | 447 | 378 |
| 原图，后续七步 | 2,408,448 | 25 | 25 |
| 重排图，全部步骤 | 8,945,664 | 0 | 0 |

首次推理时，第 0 层查询投影的 2,048 列中只有第 856 列发生变化。原图通道 6、7 的权重为 `[39, 112]`。
位置 0 的激活编码为 `[145, 253]`，相邻乘积和为 `145 × 39 + 253 × 112 = 33,991`。
截到 32,767 后，即使再按激活零点 136 做补偿，仍少了 1,224。

| 位置 | 截断前的两项和 | 原图点积 | 重排后点积 | 差值 |
|---|---:|---:|---:|---:|
| 0 | 33,991 | 41,772 | 42,996 | −1,224 |
| 10 | 33,548 | 42,279 | 43,060 | −781 |
| 12 | 33,991 | 41,772 | 42,996 | −1,224 |
| 15 | 34,098 | 38,807 | 40,138 | −1,331 |
| 17 | 33,762 | 44,212 | 45,207 | −995 |

[projection.py](projection.py) 读取两套操作数、实际 `Gather` 表和实测有符号输出。
[Projection.lean](Projection.lean) 检查该列的 **19 行和 1,024 个通道**。
`sound` 证明两个操作数使用同一排列、修正后的所有相邻对均安全，并且按任意顺序累加拓宽后的各项都得到实测值。
修正后的点积等于中心化整数点积，实测差值等于原图各对的截断误差总和。`offsets` 给出字节访问边界。
运行 `lake --wfail build qorder qgreedy` 后，可用 `python3 examples/mlas/test_projection.py` 运行小型正反例。

## 固定 WikiText 块

将[测试集各行](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
用两个换行符拼接，分词时不额外添加特殊标记。用空缓存和位置 0 至 127 的输入预测位置 1 至 128。
`qgreedy --rows` 逐行核对 128 个预测及完整 FP32 分数，困惑度用 float64 交叉熵计算。
表中同一行内的各图在生成任务和 WikiText 上均检查了完整 logits、缓存和 token ID 的字节一致性。

| CPU | 图 | 命中数 / 128 | 困惑度 |
|---|---|---:|---:|
| 虚拟 | `stock`, `raw` | 53 | 35.47099 |
| 虚拟 | `perm`, `recode`, `safe`, `sparse` | 50 | 36.07812 |
| 原生 | `raw` | 52 | 31.55483 |
| 原生 | `stock`, `perm`, `recode`, `safe`, `sparse` | 50 | 34.20376 |

在虚拟 CPU 上，原图和重排图的 8 个生成 ID 一致，但 logits 和缓存的哈希不同，WikiText 有 26 个位置的预测发生变化。
虚拟和原生 CPU 上的修正图都命中 50 次，仍有 24 个位置的预测不同。
这个小样本无法证明模型质量普遍改善，也不能据此推断物理 CPU 的性能。

## 生产环境默认图优化

`--optimized` 使用 [ORT_ENABLE_ALL](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)。
每个优化会话另在开启图导出的条件下复跑，要求输出字节完全一致。
在这个模型上，同一 CPU 上各图在开启和关闭优化后的全部输出字节也相同。
[qfusion.py](qfusion.py) 逐一核对 196 个投影对应的浮点激活输入、可能存在的 `Gather` 表以及权重、缩放因子和零点的字节。

| 图 | 节点数变化 | MatMulIntegerToFloat | DynamicQuantizeMatMul | MatMulInteger |
|---|---:|---:|---:|---:|
| `stock` | 1,312 → 638 | 138 | 56 | 2 |
| `perm` | 1,424 → 806 | 194 | 0 | 2 |
| `recode` | 1,312 → 638 | 138 | 56 | 2 |

[四张表的方案](../deploy/plans/qwen3.json)加入 112 个激活通道重排操作。
三张优化图中未融合的两个投影都是第 16 层 MLP 的 gate 和 up 投影，两者共享一个缩放因子乘积。

发布版模型依赖 ORT 扩展。ONNX 1.20.1 通用检查器无法识别其中空域、opset 14 的 `SimplifiedLayerNormalization`。
对该模型的诊断图，脚本重新读取 protobuf，只移除新增输出声明，再与原图完整消息比较。
ORT 和 QEMU 的执行、文件采集、图与张量提取以及整模型数值比较都属于实测。
Lean 证明从已核对的字节开始，采用上文所列的整数运算和解码语义。
