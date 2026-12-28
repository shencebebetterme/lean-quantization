# 在原版 ORT CPU 执行提供程序上运行 Qwen2.5 贪婪生成

[English](QWEN.md) · [Qwen3](QWEN3.zh-CN.md) · [ARC 选项](ARC.zh-CN.md) · [MiniLM 实验和环境配置](README.zh-CN.md) · [全零行干预](MERCURY.zh-CN.md) · [原图单点干预](DIRECT.zh-CN.md) · [自动修正](GUARD.zh-CN.md)

在 QEMU 的 Haswell-v2 虚拟 CPU 上，我们向 [ONNX Community 导出的 Qwen2.5-0.5B-Instruct INT8 模型](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct)
提问 “What is the capital of France?”。原图开始重复问题中的短语。使用两张共享通道重排表的图回答 “The capital of France is Paris.”。
两者都保留有符号权重，执行日志均显示进入了原版 ORT 1.24.4 wheel 的 AVX2 U8×S8 指令块。
原图在原生 AVX-512 VNNI 主机上同样回答 Paris。

## 运行

按[环境配置](README.zh-CN.md#复现)准备固定版本的依赖和 QEMU，可跳过 MiniLM 模型准备。
请从仓库根目录运行。[Qwen 准备步骤](../qwen/)使用单独输出目录和[固定版本的公开资源](../avx2/assets.json)。

```bash
QOUT="$T/qwen"
"$PY" examples/qwen/run.py fetch --cache "$CACHE" --output "$QOUT"
"$PY" examples/qwen/run.py prepare --cache "$CACHE" --output "$QOUT" --offline
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false "$PY" examples/mlas/qwen.py \
  --cache "$CACHE" --output "$QOUT" --qemu "$QEMU" --jobs 3 --custom --switch --wiki
```

[运行脚本](qwen.py)默认运行 `stock`、`perm`、`recode` 三张标准图。`--guest-only` 可跳过原生对照。
内存有限时可用 `--jobs 1` 串行运行。每个进程加载约 512 MB 的模型，使用 4 个算子内线程和 1 个算子间线程，关闭算子内自旋和图优化。
`--custom` 另用独立进程执行本地 AVX2 算子作对照。三张标准图均不加载自定义算子库。

如需核对实际执行的指令块，可另行运行以下命令，避免同时跟踪 WikiText。此命令会重写报告。

```bash
"$PY" examples/mlas/qwen.py --cache "$CACHE" --output "$QOUT" --qemu "$QEMU" \
  --guest-only --exec-trace --jobs 3
```

脚本对照 QEMU 的指令翻译字节和指令块入口事件，在 `stock`、`perm` 上观测到 U8×S8，在 `recode` 上观测到 U8×U8。
这能识别内核类型，不能据此推断每条指令执行了多少次，也未证明指令语义。

## 词元选择和缓存

[26 个输入词元和输出摘要](qwen.json)固定了系统消息、角色标记和助手开头。贪婪解码使用每次输出的最后一行 logits，
上限 16 步，停止 ID 为 151643 和 151645。无采样、温度或额外惩罚。预填充一次处理全部输入，后续每一步都读取上一步的获胜词元和返回的 48 个键值张量。

| 虚拟 CPU 执行路径 | 生成的 ID，含实际输出的停止 ID |
|---|---|
| `stock`、`raw` | `785 6722 315 9625 374 279 6722 315 9625 374 279 6722 315 9625 374 279` |
| `perm`、`recode`、`safe`、`sparse` | `785 6722 315 9625 374 12095 13 151645` |

第 6 个生成词元第一次出现差异。原图对 ` the` 和 ` Paris` 的分数分别为 15.45148 和 12.49669，重排后分别为 11.84575 和 20.81867。
同一行内的所有模型，每一步的 **全部 logits 和 KV 张量**都逐字节一致，包含预填充时的 26 个位置。即使生成词元相同，原生与虚拟 CPU 的浮点摘要也有差异。

`--switch` 固定首个词元 785 和预填充缓存，在后续步骤换用另一张图。原图预填充、重排图续写，仍会重复。
重排图预填充、原图续写，仍会回答 Paris。两次切换后的各步 logits 和 KV 均与未切换时不同。
这说明在这条提示词下，预填充状态会影响之后的词元序列。

报告保存在 `$QOUT/mlas-qwen/trace.json`，包含逐步输入 ID、输出 ID、前五名分数，以及每一步的词元、logits 和缓存的 SHA-256。
词元以小端 int64 编码。logits 和 KV 使用行优先的小端 float32，按第 0–23 层的顺序先键后值。总摘要按推理顺序拼接完整步骤。
脚本还检查数值有限，以及旧缓存前缀逐位保持不变。

## 定位到一对通道

```bash
"$PY" examples/mlas/qwen.py --cache "$CACHE" --output "$QOUT" --qemu "$QEMU" \
  --jobs 3 --guest-only --adjacent --audit
```

`--adjacent` 在关闭图优化的条件下增加两张标准 ONNX 图。只在第 3 层的 MLP 下投影中交换
**第 2247 和 2248 个通道**（均从 0 开始），就能恢复 Paris 回答。反过来，另外 167 个投影都用共享表重排，
只让这一个投影保留原顺序，重复现象又出现了。这里比较的是一条提示词生成的词元。
这两次干预的 logits 和 KV 摘要各自都与对应的全局运行有差别。

[qproj.py](qproj.py) 从局部交换图读取实际的 Gather 索引和有符号权重。
[qorder](../../OrderMain.lean) 核实交换前有一对不安全、交换后为零，并确认移动两个索引达到了
该 4864 × 896 矩阵在排列约束下的下界。这个最小值与提示词无关。

`--audit` 在诊断副本中额外输出 96 个量化激活、96 个零点和 168 个整数投影结果。
先核实所有原始 logits 和 KV 张量逐位不变，再对每个采集到的 int32 单元重新计算去零点后的点积及有符号配对截断修正。
两条生成轨迹的长度不同。

| 虚拟 CPU 执行阶段 | 整数输出数 | 截断对数 | 修正量非零的单元数 |
|---|---:|---:|---:|
| 原图预填充 | 7,907,328 | 218 | 71 |
| 原图后续步骤 | 4,561,920 | 318 | 105 |
| 重排图全部步骤 | 10,036,224 | 0 | 0 |

原图预填充的第 16、25 个位置，该投影第 62 列的四个激活字节都等于零点 253。
权重为 `[-7, -127, 3, 0]`。四项去零点后的精确点积为零，但首对原始和从 −33,902 被截为 −32,768。
在这些相同的输入上，整列精确值分别为 2 和 7，实际得到 1,136 和 1,141。
[Adjacent.lean](Adjacent.lean) 证明，在任意前后配对项下，该局部交换的差值都是 1,134。
它没有假设全图重排后前面各层还会产生相同输入。

## 贪婪解码的精确复核

[Greedy.lean](../../Quantization/Greedy.lean) 证明，检查器接受当且仅当文件尺寸正确、全部 binary32 值有限、每一步取第一个最大值，并恰好在首个停止 ID 或达到步数上限时结束。
它还证明给定字节只能接受一个输出序列。运行脚本保存每一步最后一个位置的整行 logits，并用 `qgreedy` 核对每次选择的全部 151,936 个分数。

```bash
lake --wfail build qgreedy
python3 examples/mlas/test_greedy.py
.lake/build/bin/qgreedy "$QOUT/mlas-qwen/perm.logits.f32" 785 6722 315 9625 374 12095 13 151645
```

证明从采集到的 logits 出发。ORT 执行、KV 传递、文件采集及模型转换仍依赖实验核对。

## 固定的 WikiText 数据块

`--wiki` 将 [WikiText-2 raw 测试集](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
的各行用两个换行符连接，再分词，不额外添加特殊词元。使用空缓存，将最前面的 128 个词元作为输入，预测索引 1 到 128 的词元。
从 FP32 logits 读取后，交叉熵使用 float64 计算。

| CPU | 模型 | 128 个位置中的首选命中数 | 困惑度 |
|---|---|---:|---:|
| 虚拟 | `stock`、`raw` | 23 | 767.92 |
| 虚拟 | `perm`、`recode`、`safe`、`sparse` | 46 | 47.53 |
| 原生 | `raw` | 25 | 807.60 |
| 原生 | `stock`、`perm`、`recode`、`safe`、`sparse` | 50 | 44.55 |

这些数值只对应这一个数据块，不能用于估计整份语料上的质量或物理 Haswell 机器上的性能。

## ORT 默认图优化

```bash
"$PY" examples/mlas/qwen.py --cache "$CACHE" --output "$QOUT" --qemu "$QEMU" \
  --jobs 3 --wiki --optimized --adjacent
```

`--optimized` 增加使用 [ORT 默认优化级别](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)的运行。
脚本确认新会话的默认级别为 `ORT_ENABLE_ALL`，保持 CPU 执行提供程序、输入和线程设置相同。
每张图另用一个会话导出优化后的图，要求与未导出的会话逐字节匹配全部 logits、KV 和词元。
与硬件相关的临时 ONNX 文件每张约占 650 MB，检查后自动移除。

虚拟 CPU 上，优化后的原图从词元 2610 开始，输出 “You're a helpful assistant, but you're not a helpful assistant. I'm”。
两种全局修复和局部交换都回答 Paris。只重排其余 167 个投影时，开头变成 “You are a Python program.”
原生 CPU 上三张标准图都回答 Paris。在各自的 CPU 上，优化后的 `perm` 与 `recode` 从预填充到生成，
以及对固定 WikiText 数据块的全部输出，均逐字节相同。

| 虚拟 CPU 上的模型 | 优化前后节点数 | MatMulIntegerToFloat | DynamicQuantizeMatMul | WikiText 命中数 / 128 | 困惑度 |
|---|---:|---:|---:|---:|---:|
| `stock` | 3,264 → 2,237 | 118 | 48 | 25 | 687.92 |
| `recode` | 3,264 → 2,237 | 118 | 48 | 46 | 51.12 |
| `perm` | 3,360 → 2,381 | 166 | 0 | 46 | 51.12 |
| `adjacent` | 3,265 → 2,239 | 119 | 47 | 51 | 37.15 |
| `except` | 3,359 → 2,379 | 165 | 1 | 25 | 661.14 |

每行剩下两个 `MatMulInteger`，对应第 14 层的门控投影和上投影，在优化图中共用量化尺度的乘积。
原生三张标准图均命中 49 个，困惑度 59.54。这些数值只对应一个 128 词元的数据块，不能用于给其他输入上的修复效果排序。

[qfusion.py](qfusion.py) 按节点名称逐一匹配 168 个投影，沿激活路径追溯到浮点输入，
对比源张量名称、Gather 索引与轴、权重、尺度和零点。常量核对形状、数据类型和内容摘要。
`trace.json` 的 `optimized` 部分记录每个投影的算子和全部算子计数。
这些图级检查未涉及内核内部打包权重的布局，也没有将浮点差异归因于某个融合算子。
加 `--exec-trace` 可核对虚拟 CPU 的指令证据。前述逐整数单元检查仍针对未融合的图。

## 流式核对教师强制下的逐行预测

同一个程序也能逐行核对互相独立的预测，不使用停止条件。第一个文件按行存储小端 binary32 logits，
第二个文件按相同顺序存储小端有符号 int32 **模型预测 ID**。参考语料的下一个真实词元用于另行统计命中数。

```bash
.lake/build/bin/qgreedy --rows "$LOGITS" "$PREDICTIONS" 151936 128
```

末两个参数可省略，默认每行 151,936 列，每块 128 行，即 77,791,232 字节 logits。
末块可少于 128 行。程序拒绝空输入、多余字节和截断文件。成功退出码为 0，拒绝数据为 1，
参数或 I/O 错误为 2。JSON 字段 `rows`、`blocks` 统计完整通过的总行数及块数。

对每个数据块，`Quantization.Greedy.Rows.check_iff` 证明，通过检查当且仅当字节长度正确、
所有值均有限、每个预测都与 `ArgMax.first` 一致。编译后的循环每次把四个字节读入定长整数。
正负零的排序键相同，同分取下标最小者，负数及越界 ID 均被拒绝。证明将这种比较与以 2⁻¹⁴⁹ 为单位的精确整数比较联系起来。
`stream` 将这一结论扩展到所有已通过数据块的有序拼接。`stream_unique` 证明，对于完全相同的 logits 字节，
更改分块边界不可能得到不同的已通过预测。`--wiki` 会核对全部 128 个预测并在报告旁保存 ID 文件。
文件 I/O、参考词元对齐和困惑度计算仍在证明范围外。
