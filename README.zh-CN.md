# Lean Quantization · 量化推理

检查 INT8 舍入和 ONNX 图改写，跟踪量化编码的差异如何影响模型输出。

[English](README.md) · [逐轴量化实验](examples/axis/README.zh-CN.md) · [交互实验室](examples/pipeline/showcase/README.md) · [Hexagon 论文](https://hexagonmath.org/2612.12388v1) · [BibTeX](#引用) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md)

> **转置后漏写量化轴，18 个 INT8 编码变了 12 个，反量化后的校准值却全部相同。**

将 ONNX 的量化和反量化算子（QDQ）移到 `Transpose` 之后，要核对每个输出位置是否仍用原通道的尺度和零点。本例换一组输入就有 7 个反量化值发生变化。

## 转置后的量化尺度属于哪个通道？

在仓库根目录运行。装好 [Lean 4.35.0](lean-toolchain) 和 Python 3.10+ 后即可离线复验，无需安装 ONNX。

```sh
lake --wfail build Quantization.QAxis
python3 -S scripts/qdq_axis.py examples/axis/nchw.json

# 反例，预期退出码 1
python3 -S scripts/qdq_axis.py examples/axis/omitted.json
```

| [检查器](scripts/qdq_axis.py)读取的记录 | 校准编码变化 | 校准值变化 | 探测值变化 | 退出码 |
| --- | ---: | ---: | ---: | --- |
| [显式指定 `axis=-1`](examples/axis/nchw.json) | 0 | 0 | 0 | `0` |
| [省略目标轴](examples/axis/omitted.json) | 12 | 0 | 7 | `1` · `axis_mismatch` |

这次转置将 NCHW 的 `[1,3,3,2]` 变为 NHWC 的 `[1,3,2,3]`。高度和通道数都是 3，默认轴 1 指向高度，形状检查也能通过。**将目标图中 `QuantizeLinear` 和 `DequantizeLinear` 的轴都设为 `-1`（即轴 3）**即可恢复正确映射。

两份报告中的 `runtime_mismatches` 都为 0，说明 ONNX 参考解释器和 ONNX Runtime CPU（优化开启及关闭）的实测值分别符合各自的图。在探测输出的第 1 个位置（从 0 开始），原图按步长 1/4 将 1/8 舍入为 0。选错轴后步长变为 1/8，反量化后仍是 1/8。

对通过检查的改写，[Lean](Quantization/QAxis.lean#L194) 从[轴和通道参数的对应关系](Quantization/QAxis.lean#L41)证明地址一一对应，任意 1/16 网格输入的编码和反量化值都相同。以下命令将通过的证书保存到新路径并复验。

```sh
out=$(mktemp -d)
python3 -S scripts/qdq_axis.py examples/axis/nchw.json --write "$out/Axis.lean"
python3 -S scripts/qdq_axis.py examples/axis/nchw.json --verify "$out/Axis.lean"
```

这条有界 L5 路径限静态秩 2–6、最多 64 个元素及指定的二次幂尺度，信任图构造、解析和采集。输入有误、证书不匹配或内核复验失败时退出码为 `2`。

[复验拒绝证书或采集自己的图](examples/axis/README.zh-CN.md#离线复验) · [项目复验命令与证明](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-quantization)

## 三种 Qwen 差异如何定位和修复

[检查自己的模型](examples/deploy/README.zh-CN.md) · [追踪一个整数的变化](examples/mlas/DIRECT.zh-CN.md) · [复核全部 ARC 记录](examples/arc/README.zh-CN.md)

| 改动环节 | 固定条件 | 实测结果与修复 |
|---|---|---|
| [权重转换](examples/reciprocal/README.zh-CN.md) | BF16 源、尺度、解码器、ORT 策略 | OpenVINO CPU 转换使 Qwen2.5 的 357,826,560 个投影字节中 **102 个变化**，3,548 道题中 1,967 道改选。用 16 字节查找表和 BF16 源文件逐字节恢复整份 ONNX。 |
| [图优化](examples/arc/PASSES.zh-CN.md) | 同一份 Qwen2.5 INT8 文件和同一 CPU | ORT 1.24.4 全优化使 **1,860 道改选**。只关两条融合规则，全部 539,068,928 个末位置词表分数逐位恢复。 |
| [整数累加](examples/onednn/Qwen3.zh-CN.md) | Qwen3 的权重、题目和评分规则 | 受控 oneDNN AVX2 配对饱和使 3,548 道题中 **1,607 道改选**。经过检查的通道重排恢复了全部末位置分数。[离线查看 970 次单点干预](examples/onednn/index.html)。 |

三组实验的对照条件各自独立。[ARC 协议](examples/arc/README.zh-CN.md)每题按一个答案词元计分。Lean 在明示条件下证明算术与图变换性质，并从已记录的分数核对决策。模型执行、浮点传播、编译器分派和文件读写依赖外部实测。表中数字只适用于记录的配置。

### 无需模型即可复核

```sh
python3 -S examples/reciprocal/check.py
lake --wfail build Quantization.Choice
lake env lean -DwarningAsError=true examples/arc/Example.lean
python3 examples/arc/prove.py examples/arc/evidence/q3.bin --split easy
```

第一条命令只依赖 Python 标准库。最后一条从 2,376 对逐题分数重新生成 Lean 证明，并用 Nanoda 独立检查导出的定理。

### 部署与编译器验证

- [检查四份 ONNX 模型](examples/deploy/README.zh-CN.md)与[探测 CPU 内核](examples/census/README.zh-CN.md)。Qwen2.5、Qwen3、Helium、Granite 共覆盖 813 个投影。前三款模型从 305 个站点中[省去 60 处 Gather](examples/assignment/ELISION.zh-CN.md)，1,248,441,856 个实测分数仍逐字节一致。
- [复现 13 个 ORT 版本的整数除法与广播反例](examples/divmul/README.zh-CN.md)，查看适用于 1.32.0 的[本地补丁和原生回归测试](examples/divmul/NATIVE.md)。也可[跟踪 Qwen 的逐词元解码和 KV 缓存](examples/qwen/README.zh-CN.md)。
- [Whisper](examples/asr/repair/README.zh-CN.md)在 160 条保留语音上评估双投影修正。[MobileNetV2](examples/litert/imagenetv2/README.zh-CN.md)在 ImageNetV2 TopImages 上两路准确率同为 73.45%，仍有 293 张图的预测不同。[离线查看逐图对照](examples/litert/imagenetv2/index.html?lang=zh)。
- 配套项目分别复核 [Safetensors 源权重](https://github.com/shencebebetterme/lean-safetensors/blob/9adc444ac367dd80419fa2e6f6e7a7c6ed957d66/docs/int8.zh-CN.md)、[StableHLO 经 XLA 和 IREE 编译的结果](https://github.com/shencebebetterme/lean-stablehlo/blob/db64c80055ae6ef6361fcb1b1563423958df63a0/docs/weights.zh-CN.md)与 [Arrow 多模型上线决策](https://github.com/shencebebetterme/lean-apache-arrow/tree/3ca003cc149aeb91192aa7f0e026bbb938b7e6cb/examples/ort)。各库可以独立构建。

## 准确率相同，答案不同

**只检查准确率，能发现多少回归？** 同一个 Qwen3-0.6B 模型的两条 CPU 路径，在 2,376 道 ARC-Easy 题上都答对 918 道。逐题比对后，**1,052 道题的选项不同**。其中 334 道由对变错，334 道由错变对，另有 384 道换成了另一个错误答案。

## 从最小舍入例子开始

[量化算术证明](Quantization/Rescale.lean) · [可执行判定器](Quantization/Audit.lean)

把 ONNX 的有符号 int8 反量化、再量化替换为 TOSA 单次舍入的 RESCALE 时，编译器需要检查舍入差异。取输入与输出尺度之比为 1/2，两个零点都为 0。**256 个输入中有 64 个会改变，宽位修正后是 0 个**。Lean 内核验证了这个计数和修正定理。这里的 25% 衡量不同输入编码的比例，不能直接推断推理精度变化。

![半尺度舍入在 −3 和 1 处产生差异。输入分数 ［1, 2］ 的获胜下标由 1 变成 0，修正后回到 1。](docs/rounding-and-argmax.svg)

[下游 ArgMax 实验](examples/argmax/README.md)把舍入差异追到最终决策。输入 `[1, 2]` 在 ONNX 中得到 `[0, 1]`，直接 TOSA 得到 `[1, 1]`。并列时取第一项，胜出下标从 1 变成 0。全部 65,536 个有序输入对中恰好 191 对改变决策。Lean 证明了完整反例集合，ONNX Runtime 和 Arm TOSA 模型逐对核对，修正后全部一致。

**只比较准确率会漏掉什么？** [UCI 手写数字实验](examples/digits/README.md)从 3,823 条训练数据拟合最近类中心分类器。在 1,797 条独立测试样本上，直接转换让准确率从 88.43% 升到 89.09%，同时改变了 **40** 个预测。其中 24 个由错变对，12 个由对变错，4 个变成另一种错误。加入修正后，17,970 个分数和 1,797 个预测都与 ONNX 一致。这里的数字只描述这一模型和数据划分。

构建后运行 `lake env lean examples/digits/Cohort.lean`，即可由 Lean 内核从[每行的量化编码和标签](examples/digits/Cohort.lean)重算决策统计。训练、模型解析和执行由独立的实验复核。数据来自 E. Alpaydin 与 C. Kaynak 的 [UCI Optdigits](https://doi.org/10.24432/C50P49)，依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用并转换为分数和预测。

[第 154 号样本的证明](examples/pipeline/Regression.lean)从 64 个像素特征和 2,600 字节的参数重算十个分数。类别 1 和 4 的原始得分分别为 862,231 和 881,269。直接转换将两者都舍入成 27，按首个最大值规则误选 1。修正后恢复为 4。[联合定理](examples/pipeline/Classifier.lean)还证明了固定形状、相同精确整数累加语义下，折叠权重转置和修正量化可以保留原始分类。运行 `python3.13 examples/pipeline/verify.py --all --digits --output /tmp/digits-run` 会生成对应的权重字节、改写证书与逐行比对结果。

[整批证明](examples/pipeline/AllRows.lean)从 **115,008 个测试特征、1,797 个标签和 2,600 字节参数**重算 17,970 个量化分数，核对改写前后的整张分数表和分类统计。Lean 还证明了每个点积的中间累加结果可以用 i32 表示，修正后全部分数和预测都与参考值一致。证明针对精确整数模型，数据读取、训练、图解析和运行时另行核对。

[跨库实验](examples/pipeline/README.md)从一个 Safetensors 文件出发，沿两次 Arrow 切片和 StableHLO 转置、重排找到原始字节。Lean 证明修正后的 RVV 数据路径与参考计算一致。复现需要另外三个私有仓库，常规构建独立运行。

**如果所有预测列同时发生行错位呢？** 让三列预测同时交换第 69、275 行。两行的真实标签都是 9，预测分别是 8、7。交换后准确率和 40 个差异行的位置都不变。两个 Arrow 列间比较依然成立，[逐行对应证明](examples/pipeline/PredictionAudit.lean)却能发现缓冲区的值和给定样本的模型计算不符。[回归测试](examples/pipeline/check_alignment.py)会实际执行这次交换。

安装 [Elan](https://github.com/leanprover/elan) 后，在仓库根目录运行以下命令。项目使用 Lean 4.35.0，无外部 Lean 包依赖。

```sh
lake build
.lake/build/bin/qaudit
.lake/build/bin/qaudit scan 1073741824 31 0 0
.lake/build/bin/qaudit rows 1073741824 31 0 0 > /tmp/half.csv
./scripts/check.sh
```

参数依次是乘数、右移位数、输入零点、输出零点。尺度比必须精确等于 `m / 2^s`。`scan` 输出 JSON，按升序列出全部反例。`rows` 输出逐输入 CSV。`check` 可接入 CI，返回 0 表示全部合法输入的输出值相同，1 表示存在反例，2 表示参数不合法。输入按完整 [-128,127] 取值，减去零点后还要满足 TOSA 对移位量的限制。

### 检查自己的分类分数

```sh
printf '[1,2]\n[2,3,7]\n' | .lake/build/bin/qaudit argmax 1073741824 31 0 0
```

每行输入一个非空有符号字节数组，参数在行内共享。第一行的胜出下标从 1 变为 0，第二行保持为 2，命令因第一行发生变化返回 1。所有行都保持原决策时返回 0。格式不对或没有任何行时返回 2，此前输出的行不代表整个文件通过。

[`robust` 有精确的含义](Quantization/Decisions.lean)。它为真当且仅当 ONNX 各项分数独立增加 0 或 1 后，取最大值的首个下标永远不变。为假时还要看 `winner_changed` 才知道本次转换是否改变了结果。这里比较整数编码，若要还原到实数排序，所有类别须共享同一个正尺度和零点。

### 何时会改变输出

令 `n=(x-iz)*m`，`d=2^s`，`q=floor(n/d)`，`r=n-q*d`。当且仅当同时满足以下三个条件，TOSA 的输出比 ONNX 大 1。

1. `2*r=d`，恰好落在两个整数中间。
2. `q` 为偶数，ONNX 选择较低的整数。
3. `-128 ≤ q+oz < 127`，饱和裁剪没有消除差异。

[半尺度证明](Quantization/Half.lean)把判据化成 `x mod 4 = 1`。例如 −3 会得到 −2 和 −1。输出零点为 0 时，改变输入零点会平移反例分布，计数仍为 64。输出零点改成 127、输入零点保持 0，恰有 32 个差异被饱和掩盖。

[低位判据](Quantization/Rvv.lean)只需检查乘积的最低 `s+1` 位是否等于 `2^(s-1)`。成立时先在宽寄存器内减 1，再加输出零点，最后饱和到 int8。先饱和再减 1 会在边界产生新错误。也可以直接选择 RVV 的 RNE 实现最近偶数舍入，RNU 则匹配此处的 TOSA 语义。

### 调整乘数能否省去修正算子

对 1/2，答案是否定的。输入 −1、1、3 等距，最近偶数舍入却给出 0、0、2。单个仿射乘加后向下取整，前两个内点输出相等时，第三个最多增加 1。[Lean 不可实现性定理](Quantization/Obstruction.lean)甚至允许同时改变输入和输出零点。

对 3/256，只需把乘数从 1610612736 改为 1610612737，移位仍为 37，即可修复唯一的反例 −128。[区间搜索器](docs/Fit.md)在固定零点时，返回全部可行正乘数区间，也可以读取按输入 −128 至 127 排列的实测输出表。它保证最终输出字节相同，数值尺度比允许改变。命令参数依次是精确分子、分母、输入零点、输出零点。

```sh
.lake/build/bin/qfit ratio 3 256 0 0
.lake/build/bin/qfit ratio 1 2 0 0   # 无解时返回 1
```

### 实测不能精确表示的尺度比

原检查器会拒绝 1/3 等无法精确表示的尺度比，也会拒绝中间乘除不精确的情况。[独立实测工具](docs/Measured.md)可以隔离其中一条静态标量 DQ→Q 边，保持张量形状，用 ONNX 参考解释器及开启、关闭优化的 ONNX Runtime CPU 遍历全部 256 个编码。命令中的 `y` 是 QuantizeLinear 输出张量名，`audit` 是新目录。

```sh
python -m pip install --only-binary=:all: -r requirements-backends.txt
python scripts/measure_onnx.py model.onnx audit --edge y
```

在固定版本的 Linux x86-64 环境中，尺度 0.125 和 0.375 的实测表可以用一次 RESCALE 实现。取 float32 尺度 0.1 和 16，输入 80 实测为 0，按存储的尺度比只舍入一次则得到 1。改用 0.1 和 1 时，−15 映到 −2、5 映到 0 这两行就能排除原零点下的全部合法乘数和移位。

只有 Lean 内核逐字节核验候选参数、TOSA 1.0.2 实际序列化图也全部匹配时才返回 0 并输出 `target.tosa`。返回 1 时查看 `report.json`，无解时有 Lean 反证，运行时分歧或数值警告会阻止拟合。参数不支持或执行失败返回 2。证明始于记录的表，浮点实现、图提取和部署环境仍须实测。

### 离线核验完整实测记录

执行 `lake build` 后，仅用 Python 标准库即可复验[两个实测样例](examples/measured/)。每份记录覆盖正向和反向扫描共 512 个位置，样例里的源 ONNX 文件和隔离探针逐字节相同。

```sh
tmp=$(mktemp -d)
python3 -S scripts/replay_measured.py examples/measured/fit.json --certificate "$tmp/Fit.lean"
python3 -S scripts/replay_measured.py examples/measured/fit.json \
  --source examples/measured/fit.onnx --probe examples/measured/fit.onnx \
  --target examples/measured/fit.tosa --require-certificate "$tmp/Fit.lean"
python3 -S scripts/replay_measured.py examples/measured/conflict.json \
  --certificate "$tmp/Conflict.lean" || test "$?" = 1
```

返回 0 时，[Lean 定理](Quantization/MeasuredTrace.lean)从乘数区间推导全部 int8 编码的单次 RESCALE 解，并证明每个实测位置的 ONNX 参考解释器、两种 ORT CPU 优化模式和 TOSA 参考模型都与 64 位运算结果相符。返回 1 时，证书给出固定零点下无解的证明，或运行时分歧的具体位置和值。无效输入、复验失败或证书错配返回 2。

`--certificate` 创建证书，若已存在则逐字节比对。`--require-certificate` 要求已有证书。复验器从记录重建证明，仅执行本地生成的 Lean。原 JSON 只追加换行也会改变证书中的 SHA-256。提供 `--source`、`--probe`、`--target` 后还会检查相应文件的摘要。

[这项 L5 证据](docs/Measured.md#offline-certificates)限于完整采集的记录。实测工具在拟合成功或证明无解时，对秩不超过 32、正反向总计不超过 2,048 个位置的探针保存 `capture.json`。更大的探针仍有首轮 256 个值的 `Proof.lean`。图提取、采集真实性和哈希计算属于可信边界，结论不外推到其他设备或融合图。

### 直接生成 TOSA 图

[转换器](examples/tosa/README.md)可以读取 ONNX 文件，按原始静态形状为每个支持的 DQ→Q 边导出独立 TOSA FlatBuffer、MLIR、参数清单与 Lean 证明。若每个通道都安全，只需一个 RESCALE。加上 `--fit` 还会先尝试逐通道调整乘数和移位，并生成候选参数的证明。如果仍无法匹配，则使用九个非 CONST 整数算子完成修正。除了逐通道常量，只需测试原始输入的至多 9 个低位，省去在图中重新计算 64 位乘积。[通用证明](Quantization/MaskPlan.lean)覆盖掩码推导、零点选择、32 位加法和饱和裁剪。

在 Linux x86-64 的 CPython 3.13 虚拟环境中运行以下命令。输入模型保持不变。工具会先重放证明，再严格检查 TOSA PRO-INT 类型和 MLIR 形状，成功后才写出目录。

```sh
python -m pip install --only-binary=:all: -r requirements-backends.txt
demo=$(mktemp -d)
python scripts/make_example.py "$demo/source.onnx" --kind channels
python scripts/lower_onnx.py "$demo/source.onnx" "$demo/target"
lake env lean "$demo/target/Proof.lean"
```

### 用真实图和指令复核

[ONNX 图检查教程](docs/ONNX.md)给出直接检查 .onnx、逐通道生成 Lean 证明并复核的命令。只接受能用整数乘法和右移精确表示的尺度比，所有输入的 binary32 中间结果也必须精确。检查失败或超出支持范围时返回 2。六通道示例的 1,536 个值里有 171 个不同，能直接定位到通道和输入编码。

可选的 `./scripts/check-backends.sh` 会生成 13 个 ONNX 图及各自的直接和修正 TOSA 图，逐项与 ONNX ReferenceEvaluator、ONNX Runtime CPU（优化开关各一次）及 TOSA 参考模型核对。5,376 个值均与对应 Lean 模型一致。刻意选择的用例中两个标准之间有 572 个差异，实际运行修正后的 TOSA FlatBuffer 时差异为零。

[RVV 探针](examples/rvv/README.md)展示仅对比字节会漏掉的情况。`.lake/build/bin/qaudit check-rvv 1073741824 38 -1 127` 返回 1，虽然 256 个输出字节全部相同，但输入 127 时只有 RNU 会置位 `vxsat`。QEMU 用两种策略检查了三种向量长度、41,472 个有符号结果和 162 个饱和标志。

**纯右移最多检查两个输入。** 对合法配置，如果精确比例为 `1/(2h)` 且 `h` 是正整数，[Lean 证明](Quantization/Probes.lean)只需考虑 `输入零点 + h` 和 `输入零点 − 3h`，跳过不在 int8 范围内的候选。命令 `.lake/build/bin/qaudit probes 1073741824 31 127 -127` 返回 1，反例是 124。两条路径都返回 −128，只有 RNE 饱和。如果一起跑完全部 256 个输入再读标志，两边都为 1，反而看不出差异。`probes` 以字节及饱和标志均等价为通过条件。遇到不支持的比例返回 2，可使用 `check-rvv` 完整检查。

尺度比固定为 1/2 时，65,536 组有符号零点中，仅 `(127,−128)`、`(127,−127)`、`(−128,127)`、`(−127,127)` 和 `(−126,127)` 能让所有输出字节一致。若要求任意输入序列的 `vxsat` 也一致，仅第一组通过。[独立枚举](tests/probes.py)复核了每一组零点。[QEMU 实验](examples/rvv/README.md#two-inputs-suffice-for-an-exact-right-shift)在这五组上分别运行整批和单个输入。

[掩码策略定理](Quantization/MaskPolicy.lean)解释了为什么修正时必须保留掩码未选中的向量元素。下一条指令会读取它们。如果把 `mu` 改成 `ma`，规范允许写入全 1。取输入等于输入零点，任何合法参数都可能产生错误的输出字节或饱和标志。回归测试在临时副本中改回这个错误选项，确认能够检出。

### 证据边界

[ONNX 算子版本 23](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html#quantizelinear-23)采用精确中间值假设。[TOSA 1.0.2](https://www.mlplatform.org/tosa/tosa_spec_1_0_2.html)只处理 `scale32=true`、`SINGLE_ROUND`、有符号字节输入输出。Lean 证明了 64 位乘加移位、饱和判据、修正和判定器的正确性。脚本还用 Python 3.10+ 的有理数和算术右移独立核对 66 组参数的每个输入。另可执行 `python3 scripts/replay.py`，使用独立的 Nanoda 检查器重放公开定理。浮点误差、图解析、编译器整体正确性和真实硬件仍须单独验证。

## 引用

Ce Shen，[《Optimal Repairs for Saturating Byte Dot Products with lean-quantization and lean-quant-audit》](https://hexagonmath.org/2612.12388v1)，Hexagon，2026 年。

[PDF](https://hexagonmath.org/pdf/2612.12388v1) · [下载 BibTeX](https://hexagonmath.org/api/bibtex/2612.12388v1)

```bibtex
@misc{hexagon:2612.12388v1,
  title={{Optimal Repairs for Saturating Byte Dot Products
          with lean-quantization and lean-quant-audit}},
  author={{Ce Shen}},
  key={hexagon:2612.12388v1},
  howpublished={Hexagon preprint hexagon:2612.12388v1},
  year={2026},
  note={Contributor credit: Ce Shen. Text origin: Primarily AI-generated.
        All parts of this contribution have been checked and understood by a human.
        Declared AI tools: OpenAI generative AI tool (AI)},
  url={https://hexagonmath.org/2612.12388v1}
}
```
