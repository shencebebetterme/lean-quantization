# ImageNetV2 上的 MobileNetV2 · LiteRT 与 IREE

[English](README.md) · [单图干预与模型证明](../README.zh-CN.md)

把同一批带标签图像送入原版 [Coral 全整型 MobileNetV2](../NOTICE.md)，并与四种编译实现逐一对照。替换范围是含 64 个算子的网络主体。输入转换及末尾的形状调整、Softmax、无符号输出转换均由原版 LiteRT 执行。仓库不包含 ImageNetV2 照片、完整模型权重或编译产物。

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

去掉 `--limit` 核验整组。即使只验证前缀，脚本仍然检查整份分数摘要。加 `--export DIR` 可把生成的 Lean 源码保存在新目录中。本机用四个进程重放 MatchedFrequency 参考路线约需四分钟。请预留数 GB 内存和临时空间。

[Rank](Rank.lean) 证明打包并行排名及汉明距离等价于逐类别比较。[Paired](Paired.lean) 逐行检查赢家、真实标签排名、修正后向量与分数差异数量，再把分块定理合成一份覆盖整组顺序的定理。汇总涵盖 top‑1、top‑5 命中数、由对变错、由错变对、赢家切换总数和最终字节差异数。[Threshold](Threshold.lean) 证明两个相邻阈值足以在满足交错条件时完成修正。[Tables](Tables.lean) 对全部 32 个通道的参数验证该条件，累加器范围为 `[-2^30, 2^30)`。目标公式在 binary32 半个间隔的边界比较精确的二进制有理数。实测单字节差异也会按该公式重放。

证明核检查给定字面量上的数学结论。数据标签、预处理、模型运行、编译结果、数据提取和打包、硬件浮点行为仍须实测。Top‑5 集合变化、并列敏感性、类别覆盖、中间张量与误差幅度由 Python 另行统计。

[Cases](Cases.lean) 将每行首层实测差异数与同一行的输出配对。若差异数为一，必须提供经过检查的累加器和两个有符号输出值。证明核会检查单字节样本数、首选类别变化数、得失数，并在两边赢家均唯一的条件下再核验变化和得失。首层差异数本身来自运行时的张量比较。每行 `.lanes.xz` 数据含三个无符号 32 位差异计数和可选的[标量证据](protocol.py)，采用小端字节序。
