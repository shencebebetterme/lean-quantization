# MobileNetV2 中改变首选类别的一个字节

[English](README.md) · [离线实验页](index.html) · [实测数据](results.json) · [AArch64 指令记录](aarch64.json) · [数据来源与许可](NOTICE.md)

在 Grace Hopper 照片的居中裁剪图上，**把一个有符号激活值从 89 换成 88**，模型首选类别就从“军装”变成了“学位帽”。这两个值源自同一个卷积结果，只是采用了两种不同的整数舍入规则。单字节替换是为了隔离影响而设计的对照实验。首层其余 401,407 个字节、全部训练权重和后续 LiteRT 算子都保持不变。

我们尝试过多张照片和多种预处理方法，选出了这个能说明问题的样例。它说明两种实现可能无法逐位等价。要估计部署中的精度或类别翻转率，仍需独立的代表性数据集。

带标签的比较见 [ImageNetV2 三组实验](imagenetv2/README.zh-CN.md)和[离线结果页](imagenetv2/index.html?lang=zh)。在 TopImages 上，两条部署路径的 top‑1 准确率同为 73.45%，10,000 次预测中有 293 次首选类别不同。另一项首层实验还提供了覆盖 12 个可能舍入差异点的[合成探针](imagenetv2/index.html?lang=zh#probeTitle)。

## 离线查看

从本地检出目录打开 [index.html](index.html)，或单独保存[原始文件](https://raw.githubusercontent.com/shencebebetterme/lean-quantization/main/examples/litert/index.html)。文件内含实际的 224×224 RGB 裁剪图、首层全部 32 个卷积核及偏置和实测记录，无需服务器或安装依赖。页面会在浏览器中用整数运算复算首层全部 401,408 个激活值，并核对完整的差异列表。后续分类得分和逐层结果来自实际运行记录。

第一个滑块支持方向键逐个检查差异位置、3×3 感受野、舍入过程和分类得分。第二个滑块展示独立编译的 64 层图，单字节图始终固定在按 NHWC 顺序出现的首个差异位置。两部分都有文字摘要，逐层结果另有完整数据表，支持中英文切换。

## 核对设备输出

只用 Python 标准库和原始字节转储文件，就能检查同一份固定模型的其他构建。在仓库根目录从实验页提取裁剪图的两种表示。原始 LiteRT 接口使用 `crop.rgb`（uint8），编译后的分类主干使用 `crop.i8`（int8）。两者都是连续的 `1×224×224×3` NHWC 张量。核对时应传入实际发送给设备的字节。

```sh
work=$(mktemp -d)
python3 -S examples/litert/refresh.py --extract-crop "$work/input"
python3 -S examples/litert/test_board.py
```

假设设备将有符号 logits 保存为 `logits.bin`，可在仓库根目录运行以下命令。

```sh
python3 -S examples/litert/board.py --input "$work/input/crop.i8" --logits logits.bin
```

- `--scores scores.bin` 核对最终 1,001 个无符号得分，可单独使用或与主干核对一起使用。logits 是同一类别顺序下的 1,001 个有符号字节。
- 如需定位差异，用 `--trace DIR` 代替 `--logits`。按 NHWC 顺序，将 64 个连续的 int8 输出保存为 `110.bin` 至 `173.bin`。JSON 结果会指出最早出现差异的算子及张量。主机安装 NumPy 后还支持 `.npy` 文件，并检查数据类型和形状。使用 NumPy 时去掉 `-S`。
- 退出码 0 表示**提供的全部输出**相同，1 表示字节不相同，2 表示输入或参数有误。即使首选类别没变，也可能核对失败。`matching_controls` 中的匹配只能给出诊断线索。单独核对最终得分无法证明中间激活相同。

[核对脚本](board.py)只需同目录的 [results.json](results.json)。它确认输入哈希，在完整转储上检查逐层哈希，并给出 logits 和最终得分相对于实测基准的差异。运行实验时，这两个文件也会复制到导出目录，其中还包括输入文件和各种图的原始 logits、得分。

## 实验路径

使用 [Google Coral](NOTICE.md) 提供的完整预训练模型 `tf2_mobilenet_v2_1.0_224_ptq.tflite`。模型共 68 个算子，所有张量都是整数类型。以 LiteRT 2.5.0 的 `BUILTIN_REF` 内核为基准，使用单线程，保留中间张量，不启用默认委托。

1. 将原始 RGB 字节送入未修改的 LiteRT 模型，得到 1,001 个 uint8 分类得分。读取 0 号算子 `QUANTIZE` 输出的有符号输入。
2. [提取](network.py)第 1 至 64 号算子、**全部 3,471,040 个 int8 训练权重**、int32 偏置、18,057 组逐通道缩放参数及原图依赖。该部分包括 36 个普通卷积、17 个逐通道卷积、10 个残差加法和 1 个全局均值算子。按包含补齐位置的稠密算式计，共有 300,775,552 次乘加。
3. [转换器](lowering.py)针对这张分类图生成 TOSA 1.0.2。使用 Arm 的 `tosa-translate` 和 `tosa-opt` 严格校验序列化后的图，并运行 Arm 参考模型。另用 IREE 3.15.0 将校验后的 MLIR 编译到 LLVM CPU 后端，再通过 `local-sync` 执行 VMFB。IREE 接收的是本地转换器生成的 TOSA。
4. 五种图各编译两次。一种返回全部 64 个中间输出，另一种只返回 1,001 个 logits，以覆盖编译器可能采用的不同融合方式。要求 Arm 和 IREE 在每个返回值上逐字节相同，两种构建的 logits 也必须相同。启用 `--aarch64` 后，在 QEMU 中再执行一套 IREE 构建，用其结果进入下一步。
5. 将 logits 送回原 LiteRT 图的 `RESHAPE → SOFTMAX → QUANTIZE` 后缀。用原始 logits 先确认切分后能恢复原始分类得分。对 `probe` 和 `first`，还将独立复算的首层输出直接送到原图第 1 号算子之后，逐层核对剩余的每个张量。

### 居中裁剪图

下表以未修改的 LiteRT 输出为基准。激活值是 64 个算子输出的总和，包含 logits。最后两列是单位为 1/256 的 uint8 softmax 得分，653 表示“军装”，668 表示“学位帽”。

| 图 | 变化的激活值 / 6,896,777 | 变化的 logits | 变化的输出字节 | 653 | 668 |
|---|---:|---:|---:|---:|---:|
| LiteRT 基准 | 0 | 0 | 0 | **59** | 55 |
| `probe`，首层仅替换一个字节 | 129,796 | 490 | 6 | 58 | **62** |
| `first`，仅首层改为一次舍入 | 1,403,789 | 650 | 8 | 52 | **71** |
| `single`，各层都采用一次舍入 | 1,838,914 | 669 | 9 | 49 | **71** |
| `double`，双次舍入扩展 | 0 | 0 | 0 | **59** | 55 |
| `portable`，基础整数算子修正 | 0 | 0 | 0 | **59** | 55 |

在 `probe` 中，`tosa.select` 仅在 `[0,0,9,24]` 选择一次舍入结果。这个位置是按 NHWC 顺序出现的首个差异。[逐点实验](probe.py)还分别把 542 个差异字节中的一个送入 LiteRT 后续网络。668 获胜 232 次，653 严格领先 205 次，另有 105 次同分，由索引较小的 653 获胜。每次都记录这两类的得分和其余 999 类的最高分。统计范围只涵盖这张裁剪图上这一组可替换的位置。

**整幅缩放对照。** Pillow 13.0.0 对居中裁剪使用 `ImageOps.fit` 和双三次重采样，对整幅照片直接双线性缩放。在后者的固定位置上，两种规则给出相同结果。基准分数为 186 和 8，五种图都选择了 653。`first` 和 `single` 分别改变了 5 和 6 个输出字节。两种修正均恢复了两种输入的全部激活值。这两种输入来自同一张照片。

## 为什么会相差一个字节

27 个 RGB 值都先减 127。精确点积加上偏置 121,025 得到 `x = 194118`，乘数 `m = 1226284507`，额外右移量 `r = 9`。

```text
x · m                     = 238043895929826
一次舍入   (x · m) / 2^40 ≈ 216.49966214  → 216 − 128 = 88
LiteRT     high / 2^9     = 110848 / 512  = 216.5 → 217 − 128 = 89
```

高位乘法的舍入制造了一个恰好落在半整数上的中间结果。对 `1 ≤ r ≤ 31`，双次舍入扩展在最终右移前加上 `2^(30+r)`，再按符号校正 `±2^30`。基础整数实现先用 `(m, 31)` 得到 int32 高位结果 `h`，再对 `h + (h >> 31)` 使用参数 `(2^30, 30+r)` 执行第二次 `SINGLE_ROUND`。当输出零点等于裁剪下界时，裁剪会隐藏负值差异，可以省去符号校正。`r = 0` 时只需要高位步骤。

这些舍入路径由实验显式指定。负面对照不能据此认定编译器存在缺陷。参考资料包括 [LiteRT 双次舍入整数乘法](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/common.cc#L81-L90)、[gemmlowp 定点运算](https://github.com/google/gemmlowp/blob/16e8662c34917be0065110bfcd9cc27d30f52fdf/fixedpoint/fixedpoint.h) 和 [TOSA 1.0.2 第 2.13.2、4.5.5 节](https://www.mlplatform.org/tosa/tosa_spec_1_0_2.html)。实现细节见[缩放参数生成](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/quantization_util.cc#L53-L102)、[卷积](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/reference/integer_ops/conv.h)、[残差加法](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/add.cc#L182-L201)和[全局均值](https://github.com/google-ai-edge/LiteRT/blob/v2.5.0/tflite/kernels/internal/reference/reduce.h#L404-L425)。

## Lean 证明的范围

| 证据 | 范围 |
|---|---|
| [Lite](../../Quantization/Lite.lean) 和 [LitePortable](../../Quantization/LitePortable.lean) | 有符号高位乘法、移位、裁剪、舍入差异的充要判据，以及两种满足算术前提的等价转换。 |
| [LiteOps](../../Quantization/LiteOps.lean) 和 [LiteConv](../../Quantization/LiteConv.lean) | 残差分支预左移 20 位、全局均值和逐通道卷积。充分界覆盖 int32 点积的任意成对重排与分块，并为重缩放预留一位。 |
| [LiteGrid](../../Quantization/LiteGrid.lean) 和 [LiteGraph](../../Quantization/LiteGraph.lean) | 空间取样、逐通道索引、跳过越界项与填充零点的等价性、张量写入和残差连线。静态检查覆盖形状、生产者编号、零点、目标编号唯一性和算术界。 |
| [Proof.lean](Proof.lean) | `topology` 核对图结构与计数。对**所有**有符号输入和共享的合法参数，`all_layers` 证明两种修正图的每层输出都与源语义一致。`same_prediction` 把 logits 的相等性传递到任意共用的确定性后缀。另有定理核对真实感受野、由 binary32 位模式恢复的一个 Q31 乘数及实测得分的首索引胜者。 |
| [Calibration.lean](Calibration.lean) 和[逐通道数据](channels.csv.gz) | 完整重放核对 18,057 个通道的实际偏置和缩放参数，满足图定理的参数前提。检查包括输入、权重和输出的 binary32 缩放值精确比率、归一化范围及舍入余量。定理仍覆盖任意共享的有符号权重。 |
| [Sensitivity.lean](Sensitivity.lean) | 核对 542 次观测的位置顺序、逐通道舍入与统计。分类结论以两类实测得分和其余类别的得分上界为条件。 |

图定理要求两边采用同样的连线和滤波器参数。权重是有符号字节，偏置位于各层记录的区间中，`0 ≤ m < 2^31`，`0 ≤ r ≤ 31`。针对本模型的适配器检查前提、计算缩放参数并提取程序。FlatBuffer 解析、全部参数与文件的对应、适配器、编译器、模拟器、实际 softmax 和运行时观测都在形式化证明之外。其他 LiteRT 构建选项、委托、硬件和模型可能采用不同算术。

## 在仓库根目录复现

### 证明和内嵌证据

安装 [Elan](https://github.com/leanprover/elan)，以使用仓库固定的 Lean 4.35.0。下面的检查只需 Python 3.10 及以上版本的标准库，无需下载模型或安装机器学习依赖。

```sh
python3 examples/litert/replay_proofs.py --channels
lake env lean -DwarningAsError=true examples/litert/Laws.lean
python3 examples/litert/refresh.py
```

重放脚本先构建导入模块与证书，再导出定理根并用 Nanoda 独立检查。省略 `--channels` 可快速检查模型图、首个感受野、分类结果、单点扫描和通用参数引理。一次 Linux 完整重放约需两分钟，峰值内存低于 2 GiB。最后一条命令核对页面内的 RGB 和滤波器哈希、许可文本、首层通道参数、逐点记录及逐层数据。

**逐通道证据。** 完整重放读取压缩 CSV 中的 53 张通道表，可用 `gzip -dc examples/litert/channels.csv.gz | head` 查看。每行包含张量编号、通道、三个正的 binary32 规格化缩放值的位模式、int32 偏置、乘数和额外右移量。[channels.py](channels.py) 把各通道特有的数据从低位到高位依次编码为 100 位，依次为 32 位权重缩放值、32 位移码偏置、31 位乘数和 5 位移位量。通道零位于最低位。Lean 按声明的通道数逐项检查，并拒绝多余的非零数据。

对每个通道，`prepared` 证明精确比率 `n / d = (输入缩放值 × 权重缩放值 / 输出缩放值) × 2^(31+r)` 舍入后得到记录的乘数。即使换成 `(n + err) / d`，只要整数误差满足 `32768 × |err| ≤ d`，结论仍成立。该余量以乘数为单位。定理 `binary64_prepared` 还将归一化比率按最接近且同距取偶的规则舍入到间距为 `2^-22` 的 binary64 网格，再按半整数向上的规则舍入到整数。所有记录通道都得到相同乘数。该模型覆盖这两次舍入，具体的浮点实现仍在证明之外。生成的 `calibrated_graph` 定理用实测逐通道参数实例化通用图定理，覆盖任意共享的有符号滤波器权重。

### 运行模型与编译器

[依赖锁](requirements.txt)面向 Linux x86-64 上的 CPython 3.13。请使用较新的 glibc 发行版。首次运行约需下载 5 MB [固定 SHA-256 的公开 Coral 数据](NOTICE.md)。本机导出的文件约占 150 MB，包含全部训练权重。CPU 完整实验通常需要几分钟。

```sh
demo=$(mktemp -d)
python3.13 -m venv "$demo/env"
. "$demo/env/bin/activate"
python -m pip install --only-binary=:all: --require-hashes -r examples/litert/requirements.txt
python examples/litert/test.py
python examples/litert/run.py --export "$demo/run"
python examples/litert/refresh.py --from-run "$demo/run"
python examples/litert/test_board.py --from-run "$demo/run"
```

默认执行全部三项。可用 `--part graphs` 单独执行编译图对照、`--part channels` 单独核对所有通道参数，或用 `--part sweep` 只运行 542 次逐点实验。默认资源缓存目录为 `~/.cache/lean-quantization/coral`，支持 `XDG_CACHE_HOME`。可通过 `--cache DIR` 指定目录。缓存齐全后可用 `--offline` 禁止因文件缺失而联网。缓存内容损坏时会拒绝运行。`--export` 需要新目录，省略后只生成临时文件。固定版本的序列化工具读取 TOSA 1.0.2 时会提示向后兼容。

完整实验从模型提取 `channels.csv`，与仓库记录逐字节核对，导出 `Calibrated.lean` 并重放所有通道的证书。脚本重新生成 [results.json](results.json) 和 Lean 证书中的数据段，要求逐字节相同并重新检查证明项。测试还会故意篡改偏置、得分、替换值、步幅和残差连线，确认检查能够拒绝错误。以下命令用原始有符号输入单独运行一个 [IREE CPU](https://iree.dev/guides/deployment-configurations/cpu/) 可执行模块。

```sh
iree-run-module --device=local-sync --module="$demo/run/portable/model.vmfb" --function=main \
  --input=@"$demo/run/crop.npy" --output=@"$demo/run/out.npy"
```

输出是 `1×1×1×1001` 的 int8 logits。最终 uint8 分类得分由 LiteRT 后缀生成。

下面分别核对恢复正确结果的导出和刻意改变舍入的导出。第二条命令会报告 `probe` 特征，按预期返回退出码 1。上面的 `test_board.py --from-run` 还会独立执行十组本机逐层图，核对全部 640 个张量。

```sh
python3 -S "$demo/run/board.py" --input "$demo/run/crop.i8" --logits "$demo/run/portable/crop.logits"
python3 -S "$demo/run/board.py" --input "$demo/run/crop.rgb" --scores "$demo/run/probe/crop.scores"
```

### 可选的 Cortex-A76 实验

```sh
python examples/litert/run.py --part graphs --aarch64 --export "$demo/arm"
```

这条命令额外交叉编译十份 AArch64 的 IREE LLVM CPU 模块。[arm64.py](arm64.py) 从 [PyPI](https://pypi.org/project/iree-base-runtime/3.15.0/) 和 [Debian Bookworm](https://packages.debian.org/bookworm/qemu-user-static) 下载约 80 MB 的固定 SHA-256 软件包。需要 binutils 中的 `ar`。程序只将指定文件解包到临时目录，无需在系统中安装。QEMU 7.2.22 以 `-cpu cortex-a76` 运行发布版 AArch64 `iree-run-module`，核对每个返回数组与 Arm TOSA 一致后，将模拟执行结果送入主机的 LiteRT 后缀。

[aarch64.json](aarch64.json) 和导出目录中的同名文件记录可执行代码段哈希和每次运行中翻译过的指令位置数。检查器在 VMFB 的 AArch64 ELF 代码段中，用唯一的连续八个机器字定位代码，再核对该范围内记录的指令字，统计 QEMU 翻译块中不同的指令地址。十种构建、两种输入的所有模拟输出均一致。以只返回 logits 的基础整数修正图为例，每种输入各匹配了 46,986 个指令位置，其中有 1,910 个 `smlal` 和 342 个 `smlal2`。这些数据不能反映指令执行频次、时延或真机性能。代码段哈希用来标识当次构建。我们在重编译时观察到一个模块的代码段哈希改变，指令位置计数和全部返回字节仍保持一致。每份指令记录都与其对应的可执行文件核对。

### 可选的浏览器回归

在独立环境中安装 `playwright==1.66.1` 和配套 Chromium，也可用 `CHROME_BIN` 指定已有的 Chromium 可执行文件。运行 `python examples/litert/test_browser.py`。离线测试覆盖 542 个位置、十组逐层数据、键盘操作、无脚本摘要、中英双语、明暗主题和 320 到 1,600 像素宽度。
