# ImageNetV2 上的 MobileNetV2 · LiteRT 与 IREE

[English](README.md) · [单图干预与模型证明](../README.zh-CN.md)

把同一批带标签图像送入原版 [Coral 全整型 MobileNetV2](../NOTICE.md)，并与四种编译实现逐一对照。替换范围是含 64 个算子的网络主体。输入转换及末尾的形状调整、Softmax、无符号输出转换均由原版 LiteRT 执行。仓库不包含 ImageNetV2 照片、完整模型权重或编译产物。

## Top‑1 准确率相同，293 张图的首选类别不同

在 **TopImages** 上，LiteRT 参考内核与故意改成单次舍入的 IREE 路线均命中 **7,345/10,000**。其中 78 张由对变错，78 张由错变对，另有 137 张变成了另一个错误答案。293 次变化里有 188 次在两边均无并列。两种修正版都逐字节匹配参考输出。

[离线查看同图配对结果](index.html?lang=zh) · [下载覆盖全部 12 对差异的合成探针](index.html?lang=zh#probeTitle) · [单字节实例](index.html?lang=zh&profile=stem&split=matched&mode=single&row=2676#witnessTitle) · [不下载模型的重放方式](#离线核验已发布的分类结果)

ImageNetV2 三组各含 10,000 张图、1,000 类。[重叠检查](evidence/overlap.json)基于原 JPEG 和裁剪后的 RGB 字节分别去重，均得到 **20,683 个不同输入**，其中 1,935 个同时出现在三组。相同摘要没有发现标签冲突。该检查只识别逐字节重复，无法识别近似重复。各组结果分开报告。

每组第一行是对照路径。命中数及失去、新增的命中数分别列出 top‑1 和 top‑5。首选变化列括号内为两边均无并列的变化次数。末列是 10,010,000 个有符号 logits 和 10,010,000 个无符号分数中分别发生变化的字节数。点击分组名可查完整报告，包括误差幅度及逐层变化数。

<!-- begin:paired -->

### LiteRT 参考内核与 IREE

| 分组 | 路径 | 命中 1 / 5 | 换首选（无并列） | 失 / 得 1 | 失 / 得 5 | 变化 logits / 分数 |
|---|---|---:|---:|---:|---:|---:|
| [matched](evidence/matched.json) | `source` | 5,820 / 8,015 | — | — | — | — |
|  | `first` | 5,803 / 8,018 | 381 (242) | 87 / 70 | 56 / 59 | 6,922,503 / 72,423 |
|  | `single` | 5,811 / 8,012 | 428 (289) | 89 / 80 | 62 / 59 | 7,060,086 / 75,135 |
| [threshold](evidence/threshold.json) | `source` | 6,728 / 8,836 | — | — | — | — |
|  | `first` | 6,713 / 8,825 | 329 (211) | 93 / 78 | 46 / 35 | 6,814,511 / 61,258 |
|  | `single` | 6,711 / 8,825 | 366 (244) | 97 / 80 | 49 / 38 | 6,959,166 / 63,471 |
| [top](evidence/top.json) | `source` | 7,345 / 9,179 | — | — | — | — |
|  | `first` | 7,346 / 9,177 | 278 (169) | 82 / 83 | 36 / 34 | 6,714,929 / 52,859 |
|  | `single` | 7,345 / 9,180 | 293 (188) | 78 / 78 | 42 / 43 | 6,858,140 / 54,357 |

### LiteRT 优化内核与其他原版运行路径

| 分组 | 路径 | 命中 1 / 5 | 换首选（无并列） | 失 / 得 1 | 失 / 得 5 | 变化 logits / 分数 |
|---|---|---:|---:|---:|---:|---:|
| [matched](evidence/cpu/matched.json) | `builtin` | 5,819 / 8,013 | — | — | — | — |
|  | `reference` | 5,820 / 8,015 | 385 (247) | 77 / 78 | 58 / 60 | 6,866,663 / 71,325 |
|  | `default` | 5,821 / 8,024 | 380 (268) | 79 / 81 | 58 / 69 | 7,066,241 / 74,984 |
| [threshold](evidence/cpu/threshold.json) | `builtin` | 6,705 / 8,829 | — | — | — | — |
|  | `reference` | 6,728 / 8,836 | 322 (205) | 70 / 93 | 39 / 46 | 6,747,546 / 60,085 |
|  | `default` | 6,725 / 8,825 | 314 (208) | 72 / 92 | 55 / 51 | 6,957,706 / 63,653 |
| [top](evidence/cpu/top.json) | `builtin` | 7,344 / 9,189 | — | — | — | — |
|  | `reference` | 7,345 / 9,179 | 265 (163) | 72 / 73 | 44 / 34 | 6,651,031 / 52,095 |
|  | `default` | 7,348 / 9,179 | 244 (168) | 71 / 75 | 46 / 36 | 6,860,300 / 54,778 |

### 默认 XNNPACK 与 IREE 首层替换

| 分组 | 路径 | 命中 1 / 5 | 换首选（无并列） | 失 / 得 1 | 失 / 得 5 | 变化 logits / 分数 |
|---|---|---:|---:|---:|---:|---:|
| [matched](evidence/stem/matched.json) | `default` | 5,821 / 8,024 | — | — | — | — |
|  | `single` | 5,819 / 8,024 | 96 (52) | 19 / 17 | 19 / 19 | 2,167,142 / 20,606 |
|  | `signed` | 5,816 / 8,016 | 379 (235) | 80 / 75 | 64 / 56 | 6,921,495 / 72,513 |
| [threshold](evidence/stem/threshold.json) | `default` | 6,725 / 8,825 | — | — | — | — |
|  | `single` | 6,718 / 8,822 | 63 (30) | 21 / 14 | 14 / 11 | 2,073,721 / 17,248 |
|  | `signed` | 6,732 / 8,812 | 297 (186) | 68 / 75 | 47 / 34 | 6,812,563 / 61,443 |
| [top](evidence/stem/top.json) | `default` | 7,348 / 9,179 | — | — | — | — |
|  | `single` | 7,347 / 9,170 | 56 (29) | 17 / 16 | 15 / 6 | 2,073,045 / 14,839 |
|  | `signed` | 7,340 / 9,172 | 235 (151) | 70 / 62 | 41 / 34 | 6,711,060 / 53,104 |

<!-- end:paired -->

三个分组中，**每种修正都逐字节复现了各自的对照路径**。每组每项比较覆盖 64 个算子输出的 68,967,770,000 个 int8 激活及 10,010,000 个最终分数字节。对应参考内核的是 `double`、`portable`，对应优化内核的是 `aligned_ext`、`aligned_core`，对应 XNNPACK 首层的是 `mixed`、`integer`。实测结论限于本机 x86-64 CPU 和锁定的软件版本。故意改变舍入是实验对照。样本上的命中率升降不足以说明某种舍入通常更准，也不能据此认定 IREE 编译器有缺陷。

- **内核选择会改变结果。** MatchedFrequency 上，LiteRT 参考内核与优化内核的 top‑1 总命中数只差 1，赢家却变化了 385 次。算子 3 在输入相同的条件下，3,067,561 个经过截断仍可见的负数半值点解释了全部字节差异。固定优化路径的 logits，只更换后处理，最终仍有 53 个分数字节变化。
- **并列很常见。** MatchedFrequency 的参考路径在最终 uint8 分数上有 5,013 张图的第 5、6 名同分，而有符号 logits 上只有 970 张。主指标按模型最终分数排名。报告同时列出两个边界的结果、索引较小者优先的统计，以及逐行独立调整并列顺序的命中上下界。
- **一个字节就能改变带标签样本的对错。** 在 MatchedFrequency 上，Q31 首层与 XNNPACK 首层的 4,014,080,000 个字节中有 5,382 个不同。2,874 张恰好只差一个字节，73 张改变首选类别。其中 36 张在两边均无并列，4 张由对变错、7 张由错变对。[第 2676 行](evidence/stem/matched.json)的坐标 (38, 40, 4) 由 6 变为 5，类别 677（口套）与 152（吉娃娃）的分数从 83/78 变为 70/91。该样本也出现在 Threshold0.7 第 1676 行。容量为 32,896 字节的整数修正表完全由模型参数导出，恢复了所有实测首层字节。

## 无数据集的编译探针

在 Linux x86-64 上使用 CPython 3.13，从仓库根目录进入。此路线只需[固定版本的九个编译依赖](requirements-iree.txt)。安装后可完全离线运行，无需下载完整模型。下方大规模实验使用另一套环境。

```sh
python3.13 -m venv /tmp/iv2-iree
. /tmp/iv2-iree/bin/activate
cd examples/litert/imagenetv2
python -m pip install --only-binary=:all: --require-hashes -r requirements-iree.txt
python run_catalog.py --offline --export /tmp/iv2-compiled
python -S catalog.py --check /tmp/iv2-compiled/sparse/host.bin
```

一张合成的有符号输入同时触发首层算术中**全部 12 对可达差异**。三个真实验证集都遗漏了同一对。可在[离线实验](index.html?lang=zh#probeTitle)中对比 Q31、FP32 与整数修正。

## 采集

在 Linux x86-64 和 CPython 3.13 环境中，从仓库根目录运行以下命令进行 12 张图的冒烟测试。使用[单图审计的固定依赖](../requirements.txt)。即使只测试少量样本，也会校验完整数据包。

```sh
python3.13 -m venv /tmp/litert-venv
. /tmp/litert-venv/bin/activate
cd examples/litert/imagenetv2
python -m pip install --only-binary=:all: --require-hashes -r ../requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture.py --split matched --limit 12 --workers 3 --export /tmp/iv2-smoke
```

省略 `--limit` 即运行每组全部 10,000 张图。可选 `matched`、`threshold`、`top` 或 `all`，默认 `matched`。用 `--export` 指定新目录。`--split all` 需下载约 3.76 GB。默认缓存为 `$XDG_CACHE_HOME/lean-quantization/coral` 或 `~/.cache/lean-quantization/coral`。可用 `--cache DIR` 更改位置，`--offline` 要求所有缓存已就绪。导出的 TOSA、MLIR 和 VMFB 文件含完整权重，请留在本地。

### 部署方案

| 名称 | 网络主体 |
|---|---|
| `source` | LiteRT 2.5.0 的 BUILTIN_REF 执行未改动的 68 算子模型 |
| `first` | 仅在第一层卷积故意采用单次舍入，之后使用修正策略 |
| `single` | 在整个网络主体故意采用单次舍入 |
| `double` | 需要二次舍入时使用 TOSA DOUBLE_ROUND |
| `portable` | 用等价的多步 PRO-INT 运算完成二次舍入，无需扩展 |

[转换器](../lowering.py) 生成 TOSA 1.0.2，Arm 工具严格校验每张图后，由 IREE 3.15.0 通过 LLVM 后端生成通用 x86-64 CPU 代码。每个方案分别编译返回全部 64 层张量和只返回 logits 的两个版本。两者的 logits 和最终分数必须一致。每组首张图还要求 Arm TOSA 参考实现、IREE 命令行和 IREE Python 运行时相符。其余样本用 local-sync 运行。修正策略必须逐字节复现 LiteRT 的全部 64 个张量。仅更改第一层时，另用原版 LiteRT 重跑第一层后的子图，核对下游每个张量。两种单次舍入方案都是在本实验的转换器中主动引入的对照。

### 数据协议与授权

[Recht 等人](https://proceedings.mlr.press/v97/recht19a.html) 按标注者选择频率构建了[三组测试集](https://github.com/modestyachts/ImageNetV2#imagenetv2)。固定[作者发布的归档](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c)到版本 `d626240be2538720e83103a0e1178d24aca8b12c`，文件大小与 SHA-256 见 [corpus.py](corpus.py)。[上游授权说明](https://github.com/modestyachts/ImageNetV2#license)明确指出 Flickr 照片不在代码许可证覆盖范围内。使用时请遵循适用条款和各图像的权利限制。实验只在本地下载、评测，不发布其中的照片。

每组必须恰有 1,000 个数字类别，每类 10 个 JPEG 文件。[与 ImageNet2012 一致的类别编号](https://www.tensorflow.org/datasets/catalog/imagenet_v2)从 0 开始。模型输出 0 表示背景，因此数字目录加 1 即真实类别对应的输出编号。各类内部按文件名排序，先枚举类内序号，再按数值枚举类别。每连续一整组 1,000 行覆盖全部类别一次。冒烟测试的前缀不用于估计准确率。沿用[单图实验](../network.py)的预处理，用 Pillow 13.0.0 将图像转成 RGB，再用 `ImageOps.fit` 居中裁成正方形，双三次重采样到 224 × 224。测量结果对应这个指定流程。三组测试集可能有重叠，须分别报告。

## 优化 CPU 内核

第二项实验的目标是在 x86-64 上匹配 **LiteRT 的优化内置算子**。在当前目录运行 `python cpu.py --split matched --limit 64 --workers 3 --export /tmp/iv2-cpu`，可以沿用相同数据缓存。参考内核、优化内置算子和默认运行时都执行未修改的模型。本机默认路径启用了 XNNPACK。额外的观测版本公开默认路径的中间张量，并要求其最终分数与原版一致。所有路径另行执行对应的后处理子图，同时测量在相同 logits 上切换参考与优化后处理的差异。

对优化 CPU 路径，普通卷积的第二次舍入在中点向正无穷取整。7×7 平均池化先累加原始有符号值，单独计算并舍入偏置。这个公式参考了[专用 int8 平均池化实现](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/optimized/integer_ops/mean.h)。残差分支保留参考内核的有符号舍入。两种转换分别用扩展和多步 PRO-INT 运算处理其余有符号舍入。脚本要求两种 IREE 实现在所有网络主体观测点、独立编译的 logits 输出及优化后处理之后，都与优化内置算子逐字节相同。

这项测试针对指定软件包和本机实际选择的执行路径。另一种 CPU 可能使用不同内核。[LiteRT 量化规范](https://ai.google.dev/edge/litert/models/quantization_spec)允许不同实现出现微小数值差异。复现实验若发现偏差，需要进一步调查内核和硬件的选择，单凭输出差异不能判定编译器或运行时存在缺陷。

### 7×7 全局平均池化的穷举检查

在相同环境运行 `python mean.py`。它只需要 Coral 模型和标签文本。若使用已有缓存，传入 `--offline`，必要时加上 `--cache DIR`。脚本从模型中取出原平均池化算子，两种池化规则分别经 TOSA 和 IREE 编译。每个通道填入一组 7×7 输入，使总和覆盖 −6,272 至 6,223 的**全部 12,496 个整数**。每种实现利用模型的 1,280 个通道运行 10 次。末批不足的通道重复最大总和，不计入结果。

其中 **1,188** 个总和在优化内核上输出增加 1，其余 11,308 个相同。对这些构造输入，参考内核和优化内核都与各自的 Arm TOSA、IREE 编译结果逐字节相符。按总和升序交替写入参考、优化的有符号字节，SHA-256 为 `ac799f22ba5847017d92242f996a1cb1b0577d249e78b425b256621befad3311`。

[CPU.lean](CPU.lean) 证明了截断后仍可见的负半整数条件、两种平均值的精确整数公式、误差上界和差异总数。证明以准备好的乘数和偏置为输入。模型解析、浮点参数准备、解释器执行与编译仍需实测。每个总和取一种构造排列验证实现。证明覆盖基于总和的整数公式及全部允许的总和。

## 默认 CPU 图中的 IREE 分区

在同一环境运行 `python stem.py --split matched --workers 3 --limit 128 --export /tmp/iv2-stem`。只把第一层卷积交给 IREE，随后回到默认 LiteRT 解释器和 CPU 委托，执行原模型中剩余的算子。先用原版第一层输出驱动同一后续子图，要求分类分数完全一致。另一份增加观测输出的子图用于核验下游张量。每种分区都经 IREE 编译，每组首张图片还与 Arm TOSA 参考实现及 IREE 命令行对照。

- `single` 与 `signed` 分别用常见的 Q31 单次舍入和有符号两步舍入。
- `mixed` 将 int32 累加器转换为 binary32，乘以 binary32 通道系数，按 [TOSA CAST 规则](https://www.mlplatform.org/tosa/tosa_spec_1_0_1.html#_cast)取整，再加零点并截断到 int8。
- `integer` 面向 PRO-INT，先计算 Q31 候选值，再用两次 GATHER 从 32 × 257 的 int32 阈值表读取相邻边界。累加器在候选区间外时，通过比较与选择修正一个码值。阈值表占 32,896 字节，仅由模型参数生成。运行时无需浮点乘法。

两种匹配方案都必须复现默认委托的可观测张量以及原版模型的最终分数。委托信息来自运行时日志，并通过检查委托节点输出编号核对。观测相符只说明这个部署上的行为，不能据此反推内核内部实现。

## 离线核验已发布的分类结果

在本目录运行以下命令即可。前三条只依赖 Python 标准库，无需照片、模型或编译器。最后一条重放前面生成的小样本。

```sh
python -S test.py
python -S audit.py
python -S audit.py --split threshold
python -S audit.py --run /tmp/iv2-smoke
```

默认核验 MatchedFrequency，可加 `--profile reference`、`--profile cpu` 或 `--profile stem` 选择一条路线。新采集的目录会自动提供路线和分组名称。归约脚本核验数据集和结果摘要，检查修正后的激活。完整运行对照已发布的 JSON，小样本则逐字节检查对应的分数前缀。离线检查会重算全量分数统计并检查两个修正版。中间激活需要重新运行模型才能复现。

[evidence](evidence) 目录中的每条 XZ 分数流有 10,000 行，每行按[固定顺序](protocol.py)存储 5 × 1,001 个无符号字节。JSON 中的摘要对应解压后的字节。并列按输出索引从小到大取舍。Top‑5 变化按集合统计，忽略前五名内部换位。`guaranteed_correct` 和 `possibly_correct` 分别把所有同分竞争者放在真实标签之前、之后。报告还列出 logits 误差、逐层变化及类别覆盖。首层实验额外保存单字节差异的标量证据，支持独立重放。

### 证明重放

使用仓库固定的 Lean 工具链和 Nanoda。以下命令从公开分数生成临时证明文件。

```sh
python -S test_certificates.py
python -S certify.py --laws
python -S certify.py --split matched --limit 20
python -S certify.py --split matched --jobs 4
python -S certify.py --split matched --jobs 4 --cpu
python -S certify.py --split matched --jobs 4 --stem
```

去掉 `--limit` 核验整组。即使只验证前缀，脚本仍然检查整份分数摘要。加 `--export DIR` 可把生成的 Lean 源码保存在新目录中。使用 `--stem` 时，顶层目录包含 `Cases.lean` 和 `Specialized.lean` 的全部本地依赖。每个分组子目录包含本组 `Observed.lean` 的全部本地依赖。两者都需要仓库的 Quantization 库。本机用四个进程重放 MatchedFrequency 参考路线约需四分钟。请预留数 GB 内存和临时空间。

[Rank](Rank.lean) 证明打包并行排名及汉明距离等价于逐类别比较。[Paired](Paired.lean) 逐行检查赢家、真实标签排名、修正后向量与分数差异数量，再把分块定理合成一份覆盖整组顺序的定理。汇总涵盖 top‑1、top‑5 命中数、由对变错、由错变对、赢家切换总数和最终字节差异数。[Threshold](Threshold.lean) 证明两个相邻阈值足以在满足交错条件时完成修正。[Tables](Tables.lean) 对全部 32 个通道的参数验证该条件，累加器范围为 `[-2^30, 2^30)`。目标公式在 binary32 半个间隔的边界比较精确的二进制有理数。实测单字节差异也会按该公式重放。

[Binary32](Binary32.lean) 以 2⁻¹⁴⁹ 为单位解码所有有限非负 [binary32 编码](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_math.html)，用距离和奇偶性定义最接近且中点取偶的舍入规则。`mobileNet` 定理对 32 个实测缩放系数的位型和 `[-2^30, 2^24]` 中的每个累加器值证明，两次整数查表实现了以下计算。先将有符号整数转成 binary32，再乘以该通道缩放系数并舍入到 binary32，按最接近且中点取偶的规则转回整数，减 128 后截断到 int8。较大的负数即使转换不精确，最终也会被激活函数截成 −128。证明只需比较相邻值，无需硬件浮点或逐一枚举编码。

证明核检查给定字面量上的数学结论。数据标签、预处理、模型运行、编译结果、数据提取和打包、硬件浮点行为仍须实测。Top‑5 集合变化、并列敏感性、类别覆盖、中间张量与误差幅度由 Python 另行统计。

[Cases](Cases.lean) 将每行首层实测差异数与同一行的输出配对。若差异数为一，必须提供经过检查的累加器和两个有符号输出值。证明核会检查单字节样本数、首选类别变化数、得失数，并在两边赢家均唯一的条件下再核验变化和得失。首层差异数本身来自运行时的张量比较。每行 `.lanes.xz` 数据含三个无符号 32 位差异计数和可选的[标量证据](protocol.py)，采用小端字节序。

### 从两份 MLIR 输入到逐点证明

首层[混合精度](evidence/stem/mixed.mlir)与[纯整数](evidence/stem/integer.mlir)编译输入含有相同的 864 个有符号权重和 32 个有符号偏置，按 [Apache 2.0](../LICENSE-CORAL.txt) 从 [Coral 模型](../NOTICE.md)提取并翻译为 TOSA。仓库文件省去 Arm 打印器末尾的额外空行。[artifact.py](artifact.py) 哈希之前先还原这个字节。每次重新运行首层或 AArch64 实验都会逐字节对照两份 MLIR，核验序列化 TOSA 的摘要，并在相应 flatbuffer 中定位权重、偏置、缩放参数、偏移量和阈值的原始字节。

```sh
python -S artifact.py
python -S certify.py --laws --export /tmp/iv2-proofs
# 可选，使用 stem.py 或 aarch64.py 新导出的目录
python -S artifact.py --run /tmp/iv2-stem-run
```

生成的 `Compiled.lean` 含有 32 个十进制字面量的精确有理数、整数乘数与移位量、滤波器、偏置、偏移量和 8,224 个查表值。[Lookup](Lookup.lean) 证明十进制数舍入后得到预期的 binary32 编码，两次 GATHER 的平坦地址均在界内且读出指定阈值。`Compiled.deployed` 覆盖任意有符号输入张量和全部 112 × 112 × 32 个输出坐标，包括最后一行与最后一列。证明检查累加与重缩放范围、零点填充、跳过越界乘法、配对分块以及两个模型输出值的相等性。`--laws` 与 `--stem` 都会调用 Lean 和 Nanoda 重放。固定文本和专用提取器把字面量数组接到手写算子模型。MLIR 解析、图结构匹配和编译器正确性仍在证明范围之外。

### 一个张量触发全部可能的标量差异

[差异清单](evidence/stem/catalog.json)精确列出了 Q31 单舍入和混合精度算术在首层输出不同的 **12 对（输出通道，累加器值）**，涉及 11 个通道。[Disagreements](Disagreements.lean) 用真实有符号权重为点积求界，再把 255 个阈值间隙分别与该闭区间相交。正向证明排除所有其他组合，反向证明为每一对构造一个合法的 3 × 3 × 3 有符号输入块。Python 用有界子集和搜索生成这些块。Lean 按原始滤波器和它们在同一张 224 × 224 × 3 输入上的位置逐一复核。生成的 `Catalog.lean` 中，`exact` 双向刻画可达性，`packed` 给出同时包含全部 12 例的张量。

| 输入 | 首层变化字节数 | 覆盖组合数 | 通道 10、累加值 31,413 |
|---|---:|---:|---:|
| MatchedFrequency | 5,382 | 11 | 0 |
| Threshold0.7 | 5,350 | 11 | 0 |
| TopImages | 5,429 | 11 | 0 |
| 合成探针 | 12 | 12 | 1 |

每组真实数据各含 4,014,080,000 个首层字节。三组都遗漏了**同一个例外**，此时输出 92 变为 93。通道 29、累加值 239,669 在每组都只出现一次。[census.py](census.py) 重跑原始模型与编译分区，按真实输入和滤波器重新计算每一个变化位置的累加器，检查两份完整分类向量并对照首次采集的逐行差异数。`.sites.xz` 按行号和坐标顺序为每个差异保存零起点的平坦索引、累加器和两个有符号输出（`<Iibb`），每行长度由 `.lanes.xz` 给出。没有发布原照片片段。

```sh
python -S catalog.py --export /tmp/iv2-probe
python run_catalog.py --export /tmp/iv2-host
python -S catalog.py --check /tmp/iv2-host/integer/host.bin
python -S catalog.py --check /tmp/iv2-host/single/host.bin --target single
```

以上命令无需下载模型或照片，默认编译只需固定版本的 IREE 编译器、运行时及其依赖。对照图提取自纯整数图的第一次 RESCALE 及以前的部分，并对照原始编译输入摘要。外部测试请把 `input.bin` 作为张量 109 的**有符号** int8 NHWC 输入，写出张量 110 的 401,408 个有符号字节。校验器默认比较混合精度结果，任一差异都会失败。该输入覆盖此固定分区在建模算术下的所有标量差异。其他分区、参数准备、布局错误或与舍入无关的故障仍可能需要不同的探针。

```sh
python run_catalog.py --litert --aarch64 --export /tmp/iv2-guest
python census.py --workers 6 --export /tmp/iv2-census
```

可选的探针运行还核对原版 LiteRT 默认委托、Arm TOSA 和模拟 Cortex-A76 程序。逐位置清点需要原始 ImageNetV2 压缩包。两条命令都支持 `--cache DIR --offline`。

### 只用 384 字节的整数修正参数

可达性定理还能导出更小的[编译程序](evidence/stem/sparse.mlir)。32 个通道各有至多两个例外累加值。只有一个通道存在两个例外，方向均为加一。[sparse.py](sparse.py) 发出两次广播 EQUAL、一次逻辑或、一次 ADD 和一次 SELECT。每个通道只存两个 int32 键和一个取值 −1、0 或 +1 的 int32 修正量。空键为永远无法触发的 2³⁰。常量完全从权重、偏置和缩放参数推导，不依赖标签和图像样本。

可在[离线实验页查看全部 12 对差异](index.html?lang=zh#probeTitle)，或运行 `python run_catalog.py --export /tmp/iv2-host` 编译四份 x86-64 程序。[提取器](sparse_core.py) 核验稀疏程序中的键值和修正方向。运行 `python -S certify.py --laws --export /tmp/iv2-proofs` 会生成 `Specialized.lean`。[Sparse](Sparse.lean) 证明仅在遇到可达差异时修正、加法不溢出，且**任意有符号输入**下的修正张量均与混合精度算术一致。`suffix` 定理把这一等价性传递到任意相同的确定性后续计算。建模和提取边界仍如前述。

| 首层部署产物 | 完整查表 | 稀疏修正 |
|---|---:|---:|
| 阈值表或每通道两键一方向 | 32,896 B | 384 B |
| 序列化 Arm TOSA | 41,656 B | 6,612 B |
| 本次探针运行的 x86-64 IREE VMFB | 54,446 B | 18,442 B |
| 本次探针运行的 Cortex-A76 IREE VMFB | 52,222 B | 16,746 B |
| 每个回归样本中翻译的不同 AArch64 指令地址 | 1,500 | 883 |

VMFB 大小会受嵌入路径影响。指令地址只统计 QEMU 在编译产物可执行段内翻译的位置。两者都不用于估算吞吐量。`census.py` 对稀疏实现另做了分区实验。[分组摘要](evidence/stem/sparse.json)覆盖按行排列的输入哈希、首层激活哈希以及顺序连接的最终分数字节。**每个验证集**的 4,014,080,000 个首层有符号输出字节，以及接回原始 CPU 后续网络的 10,010,000 个分数字节，均与实测默认委托一致。原有五路分数证书仍只覆盖各自的五条路径。

### 穷举编译后的重缩放路径

[sweep.py](sweep.py) 在真实 32 个滤波器的累加区间内，覆盖 **6,747,332 对不同的通道与累加值**。第一条命令只需要精简的 IREE 环境，第二条还需要完整环境和下文的 AArch64 工具。两条命令都无需照片和完整模型。

```sh
python sweep.py --offline --export /tmp/iv2-sweep
python sweep.py --arm --export /tmp/iv2-sweep-arm
```

脚本将卷积替换为有符号 int32 输入，保留并重新编译四份程序原有的重缩放运算。每批包含 112 × 112 个位置和 32 个通道。各通道从下界逐个递增，超过上界的填充位置重复末值。这些位置也参与逐项检查，统计和哈希时排除。[Sweep](Sweep.lean) 从编译输入中的字面量求界，证明各区间的每个整数在 52 批中都恰有一个有效位置，涵盖原卷积的**每个可能累加值**。Python 另用位集计算出，完整有符号输入块可达到 6,746,856 对，其余 476 对也参与检查。12 个差异点各自的可达性已有独立 Lean 证明。

[固定报告](evidence/stem/sweep.json)按批次、位置、通道顺序记录有效 int32 输入和 int8 输出流的 SHA-256。x86-64 上的 IREE、Arm TOSA 参考实现和模拟 Cortex-A76 上的 IREE 在每条路径的 20,873,216 个位置上全部一致。两种整数修正都与 binary32 最近偶数舍入和独立精确阈值搜索一致。未修正的 Q31 恰好在列出的 12 对上不同。此次单独编译时，Arm 的 MLIR 序列化器生成 TOSA 1.0.0，工具提示向后兼容。原图使用 1.0.2。此处核对的是重新编译片段的输出字节，未覆盖卷积融合，没有统计模拟指令，也不构成编译器正确性证明。

### 交错运行的 CPU 测量

[benchmark.py](benchmark.py) 先重新编译并核验四个分区，再用 `iree-benchmark-module` 在同一份合成输入上运行。程序固定到一个逻辑处理器，采用通用 x86-64 代码与 `local-sync`。每个区组都运行四个程序，每四个区组中，各程序在每个位置出现一次，并分别跟在其他每个程序后一次。上述安排重复三轮。每次调用基准工具时，预热参数为 50 毫秒，最短计时参数为 200 毫秒。

| 共享 AMD EPYC 9654，墙钟毫秒 | 单次舍入 | 混合精度 | 查表 | 稀疏修正 | 区组内查表 / 稀疏 | 稀疏更快 |
|---|---:|---:|---:|---:|---:|---:|
| [第一次](evidence/stem/timing-a.json) | 4.54 | 6.29 | 4.76 | 4.33 | 1.24× | 11 / 12 |
| [第二次](evidence/stem/timing-b.json) | 4.33 | 5.85 | 4.95 | 4.45 | 1.26× | 8 / 12 |

表内时间为首层卷积在 12 个区组内均值的中位数。耗时比先按区组相除，再取中位数。共享主机各区组的墙钟耗时比在 0.72× 到 1.63× 之间。记录文件保留迭代次数、CPU 时间和墙钟时间。这是一个分区在一份输入上的实测，不能据此推断实体板或全模型的加速效果。

```sh
python -S benchmark.py
python benchmark.py --export /tmp/iv2-timing
```

第一条命令只用标准库复核两次汇总，第二条在编译环境中测量本机。可用 `--cpu N` 选择允许的逻辑处理器，默认选第一个。

## 完整复现

按上面的方式完成安装后，在本目录运行。前两条命令只需标准库。其余命令会调用模型、编译器或 Lean 工具链。首次下载遵守前述数据使用条件。

```sh
python -S audit.py --split all
python -S report.py
for profile in capture cpu stem
do
  python "$profile.py" --split all --workers 6 --export "/tmp/iv2-$profile-run"
  python -S audit.py --run "/tmp/iv2-$profile-run"
done
python -S certify.py --split all --jobs 4
python -S certify.py --split all --jobs 4 --cpu
python -S certify.py --split all --jobs 4 --stem
```

在开发机上，三条路线的采集分别使用 12、9、6 个进程，约耗时 54、43、16 分钟。它们并行运行，CPU 负载会变化。这些数字用于规划复现实验，不用于比较性能。采集使用本地已校验缓存。全量证明每条路线分别覆盖三组、每组五个输出向量；每组共有 50,050,000 个分数字节，含两份修正后的副本。

[实验页](index.html?lang=zh)离线运行，内嵌逐行配对计数所需的标志、逐层误差和全部单字节切换记录。[类别短名](evidence/classes.json)取自 [Coral 标签](../NOTICE.md)各行第一个逗号前的内容，采用 [Apache 2.0 许可](../LICENSE-CORAL.txt)。可加 `--labels 路径/imagenet_labels.txt` 核验原始标签。更新展示内容及本文件的结果表时，运行 `python -S report.py --write`。另用安装了 `playwright==1.66.1` 和 Chromium 的环境执行 `python test_browser.py`，或通过 `CHROME_BIN` 指定 Chromium。

## 核验设备输出与 AArch64 编译分区

[回归样本](evidence/panel.json)收录 Q31 首层恰好只差一个字节且赢家变化的**全部**记录，另加每组第一张首层完全一致的图片作为对照。171 条记录（74 + 55 + 42）对应 128 个不同的 RGB 输入。每组先放对照和首个无并列的由对变错案例，余下按行号升序排列。这些样本是根据实测差异筛选出的回归用例，不能用其命中率估计模型准确率。

```sh
python device.py pack --export /tmp/iv2-panel
python device.py run --batch /tmp/iv2-panel --scores /tmp/litert.u8
python -S device.py check --batch /tmp/iv2-panel --scores /tmp/litert.u8
python -S test_device.py
```

- `pack` 校验原始归档和每张裁剪图的摘要。图片只保留在本地。加 `--split matched --limit 2` 可只打包对照样本和口套实例。默认包含三组。限制条数按每组分别计算。
- 实测自己的设备时，可用设备侧程序替换 `run`。把 `rgb.u8` 按 `batch.json` 的顺序逐图送入已固定的 Coral 模型，每张为连续 NHWC uint8 数据（1 × 224 × 224 × 3）。输出按同一顺序连续写入**每行 1,001 个 uint8 最终分数**，包含背景类，不加文件头或填充。完整输入与输出分别为 25,740,288 和 171,171 字节。
- 比对器只需 Python 标准库，会检查输入身份、顺序、文件长度及每个分数，输出首个差异、首个赢家变化、误差和配对得失。默认与已记录的 XNNPACK 结果比对。可指定 `--target reference` 或 `--target builtin`，分别对照原版参考内核和优化内核。本地运行可传对应的 `--runtime`。发现任意数值差异即返回失败，可用 `--report-only` 查看故意对照的结果。格式错误始终失败。外部程序须保证实际输出与输入顺序对应。

```sh
python aarch64.py --batch /tmp/iv2-panel --workers 5 --export /tmp/iv2-arm
python -S device.py check --batch /tmp/iv2-panel --scores /tmp/iv2-arm/integer.u8
python -S device.py check --batch /tmp/iv2-panel --scores /tmp/iv2-arm/sparse.u8
python -S device.py check --batch /tmp/iv2-panel --scores /tmp/iv2-arm/single.u8 --report-only
```

此路线使用[固定摘要的 QEMU、Debian 用户态库和 AArch64 IREE 运行时](../arm64.py)，额外下载约 80 MB。五个目标模块在模拟的 Cortex‑A76 上执行**首层卷积**。每次运行的 401,408 个输出字节都须与 Arm TOSA 参考工具及独立的 x86-64 IREE 构建一致。AArch64 的输出继续送入 x86-64 上原版 LiteRT CPU 后续网络。[目标端报告](evidence/aarch64.json)核验 855 次带指令跟踪的调用，包含实际 VMFB 可执行段内的 AArch64 乘加指令地址。这里统计的是模拟器翻译过的指令地址，结果用于功能验证，不代表实体板性能。

| 分区 | 首层差异 / 68,640,768 | 最终分数差异 / 171,171 | 赢家切换 |
|---|---:|---:|---:|
| Q31 单次舍入 | 168 | 1,682 | 168 |
| 有符号两阶段舍入 | 96,063 | 2,183 | 69 |
| FP32 修正 | 0 | 0 | 0 |
| 纯整数查表 | 0 | 0 | 0 |
| 稀疏修正 | 0 | 0 | 0 |

上表均以默认委托的原始结果为对照。五种 AArch64 输出还分别与对应的 x86-64 编译结果一致。本机用五个进程重放整批约需 145 秒。对 `pack`、`run` 和 `aarch64.py` 加 `--cache DIR --offline` 可复用已校验缓存。
