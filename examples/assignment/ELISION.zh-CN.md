# 在保证点积精确的前提下减少激活 Gather

[English](ELISION.md) · [移动量证明](ORDER.zh-CN.md) · [稀疏证据](WITNESS.zh-CN.md)

[elision.py](elision.py) 读取导出的解码模型与 ARC 参考结果，生成重排计划，
证明三项下界，安装并核验 ONNX 图，最后在 CPU ONNX Runtime 上比较每个问题
末位置的全词表输出。复核现有证书无需匹配求解器。

| 模型 | 激活站点 | 省略后保留的 Gather | 非恒等表张数 | 移动项数 | 每行省去的 U8 元素数 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 96 | 76 | 2 | 354 | 61,568 |
| Qwen3-0.6B | 112 | 97 | 4 | 639 | 35,840 |
| Helium-1-preview-2B | 97 | 72 | 3 | 382 | 140,160 |

原计划为每个站点使用非恒等排列。新计划保留所有原序已经安全的站点。
在这个模型下，其余每个站点都必须重排，才能对所有激活行得到精确结果。
这是**逐站点最小值**，同时也使所有重排站点的宽度之和最小。
末列按每个显式 Gather 写出一行 U8 激活计量。同一激活的全部使用者必须共享同一排列。
编译器融合、改用其他算术实现和实际延迟超出这里的优化目标。

## ARC 实测

三张图共删去 305 个显式激活 Gather 中的 60 个。每个模型运行全部 3,548 道
固定的 ARC 题目。测试使用 AMD EPYC 9654、CPU ONNX Runtime 1.24.4
和四个线程，关闭图优化，未加载插件。各模型以重编码图为参考。
下表链接列出模型、计划和输出摘要。

| 模型 | 末位置全词表 FP32 值数 | 不同字节数 | ARC-Challenge 答对数 / 1,172 | ARC-Easy 答对数 / 2,376 |
|---|---:|---:|---:|---:|
| [Qwen2.5](evidence/elision-qwen.json) | 539,068,928 | 0 | 355 | 845 |
| [Qwen3](evidence/elision-q3.json) | 539,068,928 | 0 | 346 | 918 |
| [Helium](evidence/elision-he.json) | 170,304,000 | 0 | 434 | 1,152 |

检查共覆盖 **1,248,441,856 个 FP32 值**和 10,644 次答题。
记录结果逐字节一致，包括未选词元及零的符号位。此次使用 `--reuse`
复核分步生成的模型与全量推理记录。[整数证明](WITNESS.zh-CN.md)
在规定条件下覆盖任意 U8 激活行。FP32 结果一致仅针对这些输入与该运行环境。

## Qwen2.5 的 CPU 时延

[逐轮记录与模型摘要](evidence/latency-qwen.json)包含 1,152 次正式计时的
`InferenceSession.run` 调用。下表给出毫秒中位数，方括号为经验第 10 至
第 90 百分位数。最后两列把每轮时延除以**同轮**原方案 `perm` 的时延，
再取 144 个比值的中位数。

| 部署方案 | 预填 64 词元 | 缓存 64 后解码 1 词元 | 预填比值 | 解码比值 |
|---|---:|---:|---:|---:|
| 原排列 `perm` | 242.15 [224.01, 311.10] | 128.03 [115.68, 150.35] | 1 | 1 |
| `elide` | 232.69 [213.82, 288.01] | 128.56 [115.60, 149.44] | 0.956 | 0.991 |
| `auto` | 201.59 [180.72, 249.95] | 127.96 [116.10, 148.00] | 0.818 | 0.990 |
| `recode` | 200.73 [183.66, 250.34] | 127.92 [115.24, 147.25] | 0.820 | 0.987 |

`elide` 在 144 轮预填中有 119 轮更快，在 144 轮解码中有 76 轮更快。
逐轮比值的第 10 至第 90 百分位区间分别为 [0.884, 1.026] 和
[0.922, 1.085]。解码结果未显示稳定优势。逐轮比值的中位数可能与
两组时延中位数之比不同。以上波动范围只描述这台共享主机上的实测，
不能据此保证加速。主机一分钟负载从 116.79 变为 96.38，
四个物理核心上的另一条硬件线程忙碌比例为 5.9% 至 11.9%。

[latency.py](latency.py) 使用三款分词器都会编码为 64 个词元的全部六道 ARC 题。
每种方案使用独立 CPU 会话，关闭图优化和线程自旋。调用线程与三个工作线程
分别固定在共享同一 L3 缓存的四个物理核心上，逻辑编号为 94、91、93、95。
所有方法先在每道题的两个阶段预热。随后每题每阶段都覆盖四种方案的全部
24 种顺序，按固定种子交错运行。计时覆盖单样本推理调用，返回全部词表分数和
全部键值张量。会话构建、输入准备、输出比对及词元选择均在计时区间之外。
每种方案的解码都使用参考预填产生的相同缓存和全词表贪心词元。
编译后的 Lean 检查器 `qgreedy` 核验每题两次贪心决策。
每轮结束后，所有输出张量都与重编码参考逐字节比较。

这里只发布 Qwen2.5 的实测时延。同一脚本也接受 `q3` 与 `he`。
按 [ARC 说明](../arc/README.zh-CN.md#实际运行)与下文准备模型。
在 Linux 主机选择四个可用物理核心。此次 Qwen2.5 进程内存峰值约为 7.1 GiB。

```sh
# 如果已有 Qwen 的 auto 图，可跳过第一条命令。
python examples/deploy/check.py repair "$CACHE/qwen05/onnx/model_int8.onnx" \
  --require-all --candidate "$MODELS/qwen/auto"
python examples/assignment/latency.py qwen --cpus 94 91 93 95 \
  --cache "$CACHE" --qwen "$QWEN" --deploy "$MODELS" \
  --elided "$RUN/elided-qwen/ordered" --output "$RUN/timing.json"
python examples/assignment/check_latency.py -v
```

测试从逐轮原始记录重新计算全部时延统计。运行测试时设置
`ORDER_MODELS="$CACHE"`，还会用三个分词器和题库重算共同长度题目集合。

## 完整复现

使用 [ARC 实验环境](../arc/README.zh-CN.md)、对应的固定依赖、仓库指定的 Lean 工具链、
lean4export 和 Nanoda。先准备参考重编码模型和分词器。以下以 Qwen3 为例。
使用新的输出目录。每次运行 Qwen，仅末位置的全词表输出就需要约 2 GiB 空间。

```sh
export CACHE="$PWD/.work/avx2/cache" RUN="$PWD/.work/elision"
export QWEN="$RUN/qwen-models" MODELS="$RUN/models"
lake --wfail build qgreedy
python examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$MODELS/qwen3"
python examples/arc/suite.py q3 --cache "$CACHE" --qwen "$QWEN" --deploy "$MODELS" \
  --modes recode --capture --output "$RUN/reference"
python examples/assignment/elision.py q3 "$CACHE" "$RUN/reference/q3/recode" "$RUN/elided-q3"
```

对 Helium，把 `qwen3` 换为 `helium`，把 `q3` 换为 `he`。对 Qwen2.5 选用 `qwen`，
参考模型由 `python examples/qwen/run.py prepare --cache "$CACHE" --output "$QWEN"`
准备。也可直接复用 ARC 全量实验未开启图优化的参考结果。重排核验命令离线使用本地缓存。

* 添加 `--layouts 2` 可用两个任务独立重放所有列在部署排列下的精确性。
  这一步可能需要数小时。
* 添加 `--reuse 已部署目录 实测结果目录` 可以直接核验已安装的图和实测结果。
  脚本仍会重新生成部署计划、证明和模型图，仅跳过待测图的推理。
* 使用 `python examples/assignment/check_elision.py -v` 可测试脚本能否拒绝
  模型标识、元数据或词表字节被更改的结果，不需要运行模型。

## 如何把证明与实测结果对应起来

1. [ordercover.py](ordercover.py) 为原序安全的站点分配恒等表，
   由编译版 `qorderdual --cover` 核验全部有符号矩阵。
   [witness.py](witness.py) 从证书重新构造相同的排列，并逐一检查计划中的
   站点信息及改写前后的权重摘要。Lean、leanchecker 和 Nanoda 核验移动量、
   非恒等表张数和重排站点数的下界。使用 `--layouts` 时还会检查所有矩阵分段。
2. [部署检查器](../deploy/check.py) 从原始权重和计划重新生成 ONNX 图，
   比对已安装的模型及全部外部数据，并检查实际的激活和权重操作数。
   两个报告绑定同一份计划文件摘要。
3. [ARC 读取器](../arc/report.py) 将参考结果绑定到固定图、分词器和问题。
   Lean 从全词表参考输出重新提取答案选项。脚本将分数和首个最大值对应的选项
   与[已发布证据](../arc/evidence)逐一比对。
4. 实测运行记录中的模型文件必须与部署结果一致。脚本逐字节比较全部 FP32 输出，
   包括答案以外的词元分数，还检查选项分数、预测与逐题元数据。
   这些检查针对已经观测到的执行。输入准备、文件关联和 ORT 执行仍在内核外。

请将模型、生成的证明输入和全词表输出留在本地。公开结果仅需包含简短的测量记录。
