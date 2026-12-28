# 在原版 ONNX Runtime CPU 执行提供程序上运行 MiniLM

[English](README.md) · [全零行干预](MERCURY.zh-CN.md) · [原图单点干预](DIRECT.zh-CN.md) · [自动修正](GUARD.zh-CN.md)

自回归生成见 [Qwen2.5](QWEN.zh-CN.md) 和 [Qwen3](QWEN3.zh-CN.md) 的 KV 缓存实验。
[ARC 实验](ARC.zh-CN.md) 定位了三处单次通道交换引发的选项变化，并提供不依赖模型权重的分数证明。

同一个[有符号 INT8 MiniLM 模型](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx)分别在 AMD EPYC 9654 和
[QEMU Linux 用户态模拟器](https://www.qemu.org/docs/master/user/main.html)的 Haswell-v2 虚拟 CPU 上运行。两者均使用未改动的 ORT 1.24.4 Linux x86-64 wheel。
发布者为该模型指定了 AVX-512 VNNI。把它部署在只有 AVX2 和 FMA 的环境中，会暴露
[ORT 文档描述的饱和问题](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection)。
QEMU 动态翻译 wheel 内的 MLAS 代码。本实验验证这组输入上的数值行为，无法据此推断物理 Haswell 机器上的性能。

## 复现

从仓库根目录执行。需要支持 AVX2 的 Linux x86-64、Bash、GCC/G++、binutils、XZ、curl、CPython 3.13 和仓库固定的 Lean 工具链。
参照机支持 AVX-512 VNNI，无 AMX。其他机器可为 `verify.py` 加上 `--guest-only`，单独的跨 CPU 见证需要两种执行路径。

```bash
set -euo pipefail
T=$(mktemp -d)
python3.13 -m venv "$T/venv"
PY=$T/venv/bin/python
"$PY" -m pip install numpy==2.1.3 onnx==1.20.1 onnxruntime==1.24.4 pyarrow==27.0.0 tokenizers==0.22.2
CACHE=$T/cache
OUT=$T/prepared
"$PY" examples/avx2/run.py prepare --cache "$CACHE" --output "$OUT"
```

可使用现成的 `qemu-x86_64`，或从 [Debian 存档](https://snapshot.debian.org/package/qemu/1%3A10.0.13%2Bds-0%2Bdeb13u1/)解压本次使用的静态程序。
下面的命令只在私有目录中解压文件，无需安装系统软件包。

```bash
curl -fsSL -o "$T/qemu.deb" https://snapshot.debian.org/file/dec1373851d29f91642c197f4a339d0d2ad25ed0
echo "ca6ede739327a20ae5a3498230c8a3a9a072c586e131bc6bcc1201eb1725e336  $T/qemu.deb" | sha256sum -c -
ar p "$T/qemu.deb" data.tar.xz | tar -C "$T" -xJf - ./usr/bin/qemu-x86_64
QEMU=$T/usr/bin/qemu-x86_64
"$PY" examples/mlas/test_audit.py
"$PY" examples/mlas/verify.py --cache "$CACHE" --output "$OUT" --qemu "$QEMU" --audit --custom
```

去掉 `--custom` 可只运行标准 ONNX 图。启用该选项会另行加载本地编译的 [AVX2 算子](../avx2/kernel.cc)作对照。
去掉 `--audit` 可只快速核对最终隐藏状态。若只需在虚拟 CPU 上运行原始图，可执行下面的命令。

```bash
"$QEMU" -cpu Haswell-v2 "$PY" examples/mlas/replay.py "$CACHE/mini/onnx/model_qint8_avx512_vnni.onnx" "$OUT/ids.npz" "$T/guest.bin"
```

运行器检查 ORT 构建版本 `2d924974ef`，仅启用 CPU 提供程序，禁用图优化 `ORT_DISABLE_ALL`，算子内使用 3 个线程，算子间使用 1 个线程，关闭算子内自旋。
[资源清单](../avx2/assets.json)固定 MiniLM 和 [BANKING77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6) 的版本。
[verify.py](verify.py) 核对每张图的 SHA-256，并对按键名排序后连接的小端 int64 输入数组核对摘要。

## 第一批数据的差异

测试集前 16 条补齐或截断到 64 个词元。表内摘要覆盖 `last_hidden_state` 按 C 顺序排列的全部 `16 × 64 × 384` 个 float32 值。

| 执行路径 | SHA-256 前缀 |
|---|---|
| 原生原图，以及原生与虚拟 CPU 的 `split`、`sparse` | `566bb55b0c056f77` |
| 虚拟 CPU 原图，以及原生与虚拟 CPU 的 `raw` | `d1378e5ddeba4852` |
| 虚拟 CPU 上运行的三种标准修正 `recode`、`halves`、`residual` | `566bb55b0c056f77` |

[MLAS 分派代码](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/platform.cpp#L381-L512)读取 CPUID 和 XCR0。[cpu.c](cpu.c) 使用相同的启动方式复核这些位。
虚拟 CPU 的 XCR0 为 `0x7`，无 AVX-512、VNNI 或 AMX。对标准图，`--audit` 在 QEMU 的 `-d in_asm` 翻译日志和 wheel 里查找连续的指令字节，
分别对应 [U8×S8](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S#L72-L82)
与 [U8×U8](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S#L376-L385) GEMM 内循环。
前者包含 `vpmaddubsw → vpmaddwd → vpaddd`，经 `recode` 后该片段消失。翻译日志显示哪些指令块被编译，不能证明指令的动态执行次数或逐条语义。

加上 `--exec-trace` 还会对原图和重编码图核对执行日志中的指令块入口地址。脚本通过管道和 GNU grep 过滤数 GiB 的事件，需多花几分钟。连接后的指令块可能不产生新的入口事件，因此每种预期片段只要求观测到匹配的入口。

[audit.py](audit.py) 另建仅增加输出的诊断副本，检查最终张量保持不变，再独立复算原图 48 个 [MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html) 的
**28,311,552 个 int32 单元**。先按零点中心化求积。对于虚拟 CPU 上的 36 个 U8×S8 投影，再针对每对相邻的**未减零点**的乘积和 `p` 加入修正量 `clip(p, -32768, 32767) − p`。
用 [Lean 已证明的安全配对判据](../../Quantization/Pair/Scalar.lean)跳过不可能饱和的项。其余 12 个动态 U8×U8 注意力矩阵乘直接使用宽整数求积。

| 激活轨迹 | 饱和对数 | 其中未掩码 | 净修正量非零的单元数 | 其中未掩码 |
|---|---:|---:|---:|---:|
| 虚拟 CPU 实际轨迹 | 30,413 | 8,124 | 30,410 | 8,121 |
| 对原生 VNNI 激活假设发生饱和 | 36,949 | 9,433 | 36,920 | 9,409 |

在首层 query 投影 `[0,0,17]`，第 98、99 项给出 `136 × (−26) + 255 × (−127) = −35,921`。
饱和到 −32,768 后多出 3,153。激活零点为 136，全列输出从 −16,966 变为 −13,813。前面各层的结果会影响后续激活，所以上表两行计数不同。

对每种标准修正，脚本逐个检查实际发出的 48 或 84 个 MatMulInteger，以原始权重复算 36 个合并后的投影，并比对原图 144 个动态输入输出张量的联合摘要。
这些实测只覆盖给定输入。[Lean 结果](../../Quantization/Pair)证明算术约定，导入、图执行、汇编、模拟和张量提取仍依赖实验核对。

## 全部 3,080 条测试样本

```bash
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false "$PY" examples/mlas/full.py \
  --cache "$CACHE" --output "$OUT" --qemu "$QEMU" --custom --jobs 7 \
  --streams "$T/streams" --exact-head
```

完整运行需数个 CPU 小时。小型主机可调低 `--jobs`，每个子进程使用 3 个算子内线程。
可选的 `--streams` 为每张图和 CPU 的组合保留 303,562,752 字节。再次运行时，脚本先检查固定的 SHA-256，再复用这些文件。
若要重新推理，请使用新目录。含 `--exact-head` 在内的全部十组对照，在模型之外约需 4 GB 空间。

[full.py](full.py) 按测试集顺序为固定大小的 193 批数据计算摘要。最后一批用最后一条真实样本重复补齐 8 行。
隐藏状态的摘要覆盖所有 FP32 值，包括补齐行和掩码位置。向量和分类统计只使用真实样本。
在该虚拟 CPU 上，原图和 `raw` 逐字节相同，三种标准修正也与 `split`、`sparse` 逐字节相同。

| CPU | 模型 | SHA-256 前缀 | 3,080 条中的正确数 |
|---|---|---|---:|
| 虚拟 | 原图、`raw` | `734b2319aace4a81` | 2,610 |
| 虚拟 | `recode`、`halves`、`residual`、`split`、`sparse` | `c0179bca907794e6` | 2,606 |
| 原生 | 原图、`recode` | `c6b805d3286e5b54` | 2,606 |
| 原生 | `raw` | `31828ca6a633acad` | 2,610 |

分类器使用掩码均值池化和 L2 归一化，在原生 `recode` 路径上用 10,003 条训练样本建立并冻结 77 个类别中心。
对虚拟 CPU 的原图和重编码图，`--exact-head` 用 [Lean](../../Quantization/Pair/Head.lean) 从存储的 binary32 隐藏状态和 binary64 中心，复核全部 6,160 个分类结果。
它精确计算掩码求和，再对全部类别分数取第一个最大值。平均和归一化产生的正比例因子对各类别相同。

| 对照 | 有差异的批数 | 改变的未掩码 FP32 单元 | 改变的向量 | 平均余弦相似度 | 改变的预测 |
|---|---:|---:|---:|---:|---:|
| 虚拟 CPU 的 `recode` → 原图 | 193 | 17,800,314 | 3,080 | 0.991463 | 54 |
| 同一 `recode`，原生 → 虚拟 | 18 | 856,997 | 179 | 0.999982 | 0 |
| 同一 `raw`，原生 → 虚拟 | 15 | 773,042 | 160 | 0.999955 | 0 |

54 个改变中有 15 个由对变错、19 个由错变对，另有 20 个从一种错误变成另一种错误。
这说明输出语义发生变化。准确率差值仅针对固定分类器和这份测试集。

`$OUT/mlas/evaluation.json` 保存逐批摘要和对照结果。NPZ 包含向量、标签和批次摘要。启用分类器时还会记录预测，并另存带样本 ID 的 Parquet。
`--guest-only` 可跳过原生推理和分类。若还要分类，可用 `--prototypes FILE` 加载原生运行生成并固定摘要的 `mlas/prototypes.npy`。

## 另一种浮点差异

跨 CPU 的首批吻合不能推广到所有批次。在 VNNI 主机上，用同一张 `recode` 图复跑测试集第 544–559 行。

```bash
lake --wfail build Quantization.Linear.Bounds Quantization.Rounding qgreedy qorder
lake env lean -DwarningAsError=true examples/mlas/Softmax.lean
"$PY" examples/mlas/drift.py --output "$OUT" --qemu "$QEMU"
```

[drift.py](drift.py) 检查第 0–4 层 Softmax 的输入及对应的量化尺度、零点均逐位相同，概率值却有差异。
第 4 层只有一个量化编码不同，位于测试样本 545、注意力头 10、查询位置 14、键位置 12，索引均从 0 开始且未被掩码。
对相同尺度 `0x3b7f5fa1`，相邻的 binary32 值 `0x3d378cbb` 与 `0x3d378cbc` 分别得到编码 11 和 12。后续 U8×U8 的第 0 列点积分别为 1,492 和 1,516。全部 32 列均发生变化。右侧输入矩阵及其零点 132 在两次运行中逐位相同。

[Softmax.lean](Softmax.lean) 先用[分类器的 binary32 解码器](../../Quantization/Pair/Head.lean)核对三个有限数的位模式，再检查精确比值取最近偶数，以及先将商正确舍入到 binary32 再取最近偶数的结果。
它证明两组 64 项点积在任意分块和排列下均得到上述结果，且所有 int32 部分和安全。
`row_effect` 证明，对于键位置 12 的 32 个值 `b`，无论其余 63 对相同的 U8 输入取何值，两侧独立分块后，原生结果减去虚拟 CPU 结果都等于 `b − 132 ≠ 0`。
Python 复跑会将两组 64 项点积和全部 32 列差值与 Lean 导出值逐一比对。证明以实测 Softmax 输出为前提，未形式化浮点 Softmax 实现。

### 复查全部有差异的批次

运行过包含原生对照的 `full.py --custom` 后，使用同一输出目录，预留约 1.5 GB 临时空间。

```bash
"$PY" examples/mlas/drift.py --all --output "$OUT" --qemu "$QEMU"
```

[cross.py](cross.py) 检查每条执行路径 193 批的有序摘要，选取所有不一致的批次。
它导出 48 个 `DynamicQuantizeLinear` 节点各自的三个输出，以及六个 Softmax 节点的输入和输出。
每次诊断运行必须保持原始隐藏状态的摘要。按图中节点的顺序，首次出现差异的量化器总是紧接 Softmax。
截至该处，各层注意力分数在两种 CPU 上逐位相同，概率值有差异，零点仍为零。
报告保存在 `$OUT/mlas/drift.json`。

| 同一张图跨 CPU 对比 | 仅编码不同 | 仅尺度不同 | 两者都不同 | 改变的编码位置数 |
|---|---:|---:|---:|---:|
| `recode` | 9 | 4 | 5 | 16 |
| `raw` | 10 | 4 | 1 | 12 |

33 组对比涉及 28 个不同的批次索引。改变的 28 个编码位置中，14 个位置的查询和键都未被掩码。
统计包含两张图之间重复出现的观测。以上只定位首个分歧量化器，不能将所有下游差异归因于单个输入。

[Boundaries.lean](Boundaries.lean) 核对 66 个尺度是否与观测到的最大值除以 255 后的结果相同。
在每个改变编码的位置，两侧各核验一个商，共 56 个。证明以精确整数距离对比**所有有限 binary32 候选值**，
并要求等距时选择偶数。所有 56 个编码都与先将商舍入到 binary32、再按最近偶数规则取整的结果一致。
将精确比值直接取整则有 13 个结果不符。

在两张图的第 111 批、第 0 层、第 1 个注意力头、查询位置 9、键位置 17，
精确比值分别为 54,739,784 / 8,421,505 和 54,739,788 / 8,421,505，均略大于 6.5。
虚拟 CPU 侧的比值舍入到 binary32 后恰为 6.5，再取整得到 6。
原生侧舍入到下一个 binary32 数，再取整得到 7。`double_rounding` 从实测位模式证明了这些结果。
证明核对复跑脚本提供的候选商，以实测 Softmax 值为前提。Softmax 计算、张量采集和寻找最大值仍依赖运行时及 Python。

### 独立内核重放

独立内核复查可执行 `python3 examples/mlas/check_proof.py`，需能在 `lake env` 下调用 `leanchecker`、`leanexport` 和 `nanoda_bin`。
脚本核对 39 个根定理的导出记录，覆盖 `threshold`、`captured_exact`、`row_effect`、binary32 舍入、局部配对和排列下界、
[实测投影列检查器](Projection.lean)、[单对截断误差](OnePair.lean)、[部分修正和单个整数单元的变化](Correction.lean)、
[答案选项检查定理](Choices.lean)及[贪婪解码与流式检查定理](../../Quantization/Greedy.lean)，并重放依赖证明，无需加载模型。
