# 将 Qwen3 的 28 次激活重排折叠进上游权重

[English](Qwen3.md) · [部署检查器](q3proof.py) · [复现脚本](q3fold.py) · [实测记录](evidence/q3fold.json) · [Qwen2.5](Deployment.zh-CN.md) · [布局定理](Fold.lean) · [单点切换](Switch.zh-CN.md) · [离线实验](index.html)

针对[已发布的 Qwen3-0.6B INT8 模型](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/blob/79346d370dfae34801d26993fda9ae2372900fd0/onnx/model_int8.onnx)，这份[有符号权重部署方案](../deploy/plans/qwen3.json)使用四张行置换表，保证相邻 U8×S8 点积不会饱和。其中 3,072 通道的表由 28 层下投影专用。把同一置换移到上游 56 个门投影和上投影的权重列，就能删除 28 次激活 Gather。随后，ONNX Runtime 将动态量化与全部 28 个下投影融合。

## 两项检查覆盖了什么

[解码器检查器](../deploy/README.zh-CN.md)先重新打开显式重排图，以原模型为基准，核验 196 个投影的 440,401,920 个有符号权重字节。[折叠程序](fold.py)读取验证后的导出。每个块的门投影和上投影必须共享量化输入、使用标量缩放，中间结果只能由预期的节点使用。接线变化和额外输出都会导致拒绝。

[Lean 上游权重检查器](fold_proof.py)随后比较 57,344 行、每行 3,072 列，覆盖重排矩阵的 **176,160,768 个字节**。它使用在 28 个下投影权重上通过行重排检查的同一张表。这张表移动了 34 个位置，其余三张表保持原状。Nanoda 复核与 Qwen2.5 相同的八个[定理根](Fold.lean)。负向测试在最后一行选择一个未移动的通道，翻转一个字节，要求检查器拒绝。

原始模型已经使用 ONNX Runtime 扩展，包括在 opset 14 的默认域里使用 `SimplifiedLayerNormalization`。部署检查器按 ORT 支持的算子范围验证。变换后的图再由 CPU 会话加载，检查算子解析和类型。该导出需要支持扩展的运行时。常规 ORT 执行不需要自定义内核库。

## 实际执行结果

| ONNX Runtime CPU 1.24.4 | 原模型 | 显式重排 | 折叠重排 |
|---|---:|---:|---:|
| 全优化后的节点数 | 638 | 806 | 750 |
| 布局 Gather | 0 | 112 | 84 |
| 全部 Gather | 3 | 115 | 87 |
| DynamicQuantizeLinear | 56 | 112 | 84 |
| MatMulIntegerToFloat | 138 | 194 | 166 |
| DynamicQuantizeMatMul | 56 | 0 | 28 |

每个优化后的图在 19 词元预填和第一次解码中产生 **392 次** CPU 投影事件，其中 56 次来自下投影。[审计程序](../mlas/qfusion.py)核对每个投影优化前后的激活来源、可选置换、权重、尺度和零点。每个词元省去 86,016 字节的逻辑 U8 输出，预填时合计 1,634,304 字节。实际内存流量取决于缓冲区复用。

关闭思考模式时，[首都问题](../mlas/QWEN3.zh-CN.md)的回答是 “The capital of France is Paris.”，连同结束标记共生成八个词元。另取 WikiText-2 的一个片段测试 128 次下一词元选择。每次运行都与[既有对照](../mlas/qwen3.json)核对全部 logits 和 KV 缓存摘要。[Lean 贪心选择检查器](../mlas/GreedyMain.lean)在每行 151,936 个 logits 上核验全部生成词元和 WikiText 首选词元。

- 原生 ORT 关闭优化或开启全部优化，均匹配原生执行的原模型。
- QEMU Haswell-v2 下，两种优化级别都匹配模拟环境中的显式重排模型。该环境的浮点摘要与原生执行不同。
- 将折叠图的 196 个投影交给 [oneDNN 3.15](kernel.hpp)，设置 AVX2 上限和原生 AVX-512 VNNI 均得到原生原模型的结果。详细日志显示每条路径九次调用，共执行 1,764 次矩阵乘。实现分别是 `gemm:jit` 和 `brg_matmul:avx512_core_vnni`。折叠后所有相邻权重对均通过饱和检查，扣除零点后的累加器绝对值统一上界为 7,669,380。

## 成对计时

| 阶段 | 显式重排中位数 | 折叠重排中位数 | 配对变化中位数 | 配对 p10 到 p90 | 更快的对数 |
|---|---:|---:|---:|---:|---:|
| 19 词元预填 | 331.07 ms | 315.59 ms | −4.04% | −9.74% 到 −0.36% | 73/80 |
| 单词元解码 | 105.86 ms | 104.31 ms | −0.97% | −3.72% 到 +7.36% | 53/80 |

预填在两轮都加快，配对变化中位数分别为 −4.51% 和 −3.93%。解码变化较小，波动更大。

[计时程序](deploy.py)使用共享 AMD EPYC 9654 上的一个逻辑 CPU，运行已优化且未插桩的 ORT 会话。每个阶段有两轮，交换会话构建顺序，每轮预热四对，合计测量 80 对。每对内的调用顺序交替轮换。解码始终用同一份 19 词元缓存，输入词元 785。百分比以每一对中显式重排图的时间为分母。计时排除模型加载，覆盖完整的 CPU 推理，包括 logits 和所有 KV 输出。oneDNN 和模拟环境的实验用于核验正确性。

## 导出与验证部署文件

使用仓库工具链、CPython 3.13 和新输出目录。导出步骤构建并运行两项 Lean 检查，获取[固定版本的输入](../deploy/assets.json)，并使用 ORT 验证带扩展算子的计算图。

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt onnxruntime==1.24.4
python examples/onednn/q3proof.py --cache .work/qwen-cache --output .work/q3-export
python examples/onednn/q3proof.py --cache .work/qwen-cache --offline \
  --candidate .work/q3-export/folded.onnx --report .work/q3-accepted.json
```

[部署检查器](q3proof.py)先复制待验证的单文件模型，在临时目录中根据固定的上游模型和四张表重建显式重排图，再核对节点、接口、常量、权重行和生产者列。禁用网络后仍可验证另一台机器交付的文件。检查器只创建 ORT 会话来解析算子与类型，无需加载自定义库或运行推理。测试中，改动第一个门投影最后一个权重字节的最低位会被拒绝。

## 复现运行与计时

完整复现实测配置时，先[构建 oneDNN](README.zh-CN.md)，再按 [QEMU 说明](../mlas/README.zh-CN.md)准备模拟器。此处的对照使用支持 AVX-512 VNNI 且无 AMX 的原生主机。

```sh
python -m pip install --only-binary=:all: pyarrow==23.0.1 tokenizers==0.22.2
python examples/onednn/q3fold.py --cache .work/qwen-cache --output .work/q3-fold \
  --onednn-prefix .work/onednn-3.15/install --qemu /path/to/qemu-x86_64 --pairs 80
python examples/onednn/q3proof.py --cache .work/qwen-cache --offline --engine dnnl \
  --candidate .work/q3-fold/dnnl.onnx --report .work/q3-dnnl-accepted.json
```

最后一条命令单独核验 oneDNN 图。它要求 196 个投影全部使用指定的自定义算子，拒绝混合注册，再恢复标准矩阵乘的注册，核对同一份折叠图。插件的实际执行由下方实测检查。

省略 `--qemu` 或 `--onednn-prefix` 即可跳过对应后端。缓存好 Qwen3、WikiText 和可选的构建输入后，可加 `--offline`。输出保留 `explicit.onnx`、`folded.onnx`、证明记录和原始计时对。启用 oneDNN 还会生成 `dnnl.onnx`、`kernel.so` 和两份详细日志。[形式化边界](Deployment.zh-CN.md#形式化边界)与 Qwen2.5 相同。上面的生成测试覆盖这个问题和这个 WikiText 片段。

## 使用七个独立会话测试 ARC

[ARC 回放程序](q3arc.py)按照数据集原始顺序，先运行 ARC-Challenge，再运行 ARC-Easy，保留每题最后位置的全部 151,936 个分数。[答题协议](../arc/README.zh-CN.md)要求每题从空 KV 缓存开始。两种优化级别各自运行一次独立的原模型参考，ORT 均使用四个线程。

| ORT 优化 | CPU 参考 | 显式重排 | 折叠重排 | 原始布局诊断 |
|---|---|---|---|---|
| 全部启用 | 原模型 | ORT | ORT | — |
| 禁用 | 原模型 | oneDNN AVX2 | oneDNN AVX2 | oneDNN AVX2 |

诊断路径先重建已固定的直接 AVX2 图，核对图字节，然后只改算子注册，把原始操作数送入 oneDNN。这项对照保留原模型中的危险相邻权重，依赖自定义算子和 AVX2 指令集上限。[日志检查器](arc_capture.py)逐题核验 196 次 JIT 矩阵乘法的描述符，包括当前输入长度。

同一行分数接受两次检查。[Choices.lean](../mlas/Choices.lean)按选项顺序提取合法答案，[qgreedy](../../Quantization/Greedy.lean)按词表 ID 顺序扫描全部分数。[并列定理](ChoiceScope.lean)解释了词表第一名属于合法选项，强制答案却选了另一个选项的情形。后者必须排在前面、分数完全相同且词表 ID 更大。全词表下一 token 单独统计，ARC 正确率只依据强制答案。

### 两个完整测试集的结果

[七路记录](evidence/q3arc.json)包含 **3,548 道题**、208,360 个输入词元，实际序列长度介于 25 到 196，共 127 种。三个 oneDNN 会话分别记录到顺序相同的 **695,408 条** `gemm:jit` 矩阵乘描述符，合计 2,086,224 次。每个会话保留 539,068,928 个末位 binary32 分数。按相同优化级别分别比较原模型、显式重排图和折叠图，差异均为**零个字**。这组负载的两次原模型参考在不同优化级别下也完全一致。

| 测试集 | 题数 | 各参考和四种修复答对 | 直接路径答对 | 选项答案改变 | 全词表第一名改变 |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | 1,172 | 346 | 344 | 555 | 853 |
| ARC-Easy | 2,376 | 918 | 918 | 1,052 | 1,653 |
| 合计 | 3,548 | 1,264 | 1,262 | 1,607 | 2,506 |

oneDNN 原布局诊断路径与折叠图在 3,548 行上的 539,068,897 个分数有差异。从精确路径切换到直接路径，493 题由对变错，491 题由错变对，623 题从一个错误答案变成另一个。**净减少两题**，实际却改答了 1,607 题。仅看 ARC-Easy，334 次损失和 334 次收益完全抵消。[离线交互实验](Switch.zh-CN.md)进一步在其中两道题上逐个切换整数输出。

1,520 题同时改变了选项答案和全词表第一名，87 题只改变选项，986 题只改变全词表第一名，955 题均未改变。全词表第一名不在合法选项中的次数分别为 1,292 和 1,458，没有观察到因并列顺序相反而选出不同合法选项的情况。[词元记录](evidence/q3tokens.i32)每题占两个小端 int32，先折叠图后直接路径。以下命令只用 Python 标准库，根据原 ARC 记录重算这两种变化并核对各路对照摘要。完整词表分数保留在本地。

```sh
python3 -S examples/onednn/arc_replay.py
```

### 复现 ARC 对照

从前面包含 oneDNN 的 `.work/q3-fold` 目录开始。下面的小测试在两个拆分各取前两题。完整测试去掉 `--first 2`，换用新输出目录。除已有模型外，建议留出 20 GiB 保存七份词表输出、控制模型、临时文件和执行日志。`--jobs` 控制并行进程数，默认为一。

```sh
python examples/onednn/q3arc.py --cache .work/qwen-cache --graphs .work/q3-fold \
  --output .work/q3-arc-four --first 2 --jobs 2
python examples/onednn/q3arc.py --cache .work/qwen-cache --graphs .work/q3-fold \
  --output .work/q3-arc-four --first 2 --verify-only
```

第二条命令离线复核本地记录。它重新生成两个 oneDNN 对照模型，把每条修复路径的全部词表字逐位与相应参考比较，重跑两个 Lean 检查器，并从 oneDNN 折叠与原始布局两条路径逐字节重建 [q3.bin](../arc/evidence/q3.bin) 的相应记录。[ARC 数据归属与验证范围](../arc/README.zh-CN.md)同样适用。

[完整报告](evidence/q3arc.json)采集时尚未记录启动瞬间的源码摘要，因此 `capture_sources_sha256` 为空。`verification_sources_sha256` 标识核验这些输出所用的代码。本次复核采用[提交 66c436a](https://github.com/shencebebetterme/lean-quantization/tree/66c436ac3c48a190ba7f1de8232d20e328bc2214) 中的 ARC 评测程序、ORT 会话辅助程序及加入来源记录的 [q3arc.py](q3arc.py)。新运行会在每个子进程开始前和结束后核对源码，并保存 `capture-sources.json`。离线复核会分开保留原先的采集摘要和本次复核摘要。禁用特定优化步骤或保存优化后模型快照的运行不在此项对照范围内。
