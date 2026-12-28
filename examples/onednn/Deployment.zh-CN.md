# 让 Qwen 前馈层直接按目标顺序输出通道

[English](Deployment.md) · [布局定理](Fold.lean) · [oneDNN 实测](evidence/deployment.json) · [标准 ONNX 实测](evidence/portable.json) · [为什么需要修正](Qwen.zh-CN.md) · [Qwen3](Qwen3.zh-CN.md) · [全零行干预](Solo.zh-CN.md)

[Qwen2.5-0.5B-Instruct INT8 的通道重排](../qwen/README.zh-CN.md)使 168 个整数投影免于相邻乘积对饱和，同时引入了 96 个激活 Gather。只需调整上游 48 个投影的权重列顺序，就能消除其中最宽的 24 个 Gather。在本次 EPYC 9654 配对测试中，26 词元的整图预填耗时在 **oneDNN 上下降约 4–5%**，在**开启全部优化的 ONNX Runtime 上下降约 7%**。单词元解码没有稳定提速。

[标准导出器](portable.py)生成无需插件的 ONNX 模型。另有 [oneDNN 版本](deploy.py)，分别在受控 AVX2 上限和原生 VNNI 调度下执行。

## 调整哪些权重

用 `p` 表示 [4,864 通道索引表](../qwen/order-4864.txt)，`p[j]` 表示新位置 `j` 对应的原始通道。只有 19 个位置发生变化。显式修正方案在线下重排降维投影的权重行，并在运行时对 U8 输入执行 `Gather(axis=-1)`。[折叠方案](fold.py)保留已重排的行，将激活排列前移到上游。

1. 在全部 24 个 SwiGLU 分支中，把门控和升维投影的权重分别替换为 `gate[:, p]` 和 `up[:, p]`。两者都已采用 [896 通道行顺序](../qwen/order-896.txt)。
2. 两个上游投影直接按所需顺序输出。类型转换、标量缩放、sigmoid 和两次逐元素乘法保持这个次序。全部行连同零在内的最小值和最大值不变，因此动态量化也能以同样的次序输出字节。
3. 直接把这些字节送给降维投影。删除冗余的 Gather 和不再使用的 38,912 字节索引表。保留 72 个宽度为 896 的 Gather，残差流和注意力归约的顺序均不变。

转换时检查权重是否只用一次、哪些节点读取受影响的中间张量、权重缩放是否为标量、激活零点是否对应正确、索引表是否由目标分支独占。遇到向量缩放或图输出直接暴露了会被重排的中间值等不支持的情形就拒绝。独立检查还会对照显式布局图，核对序列化后的权重列、其他张量、节点连线和接口。

## 运行时实际执行了什么

关闭 ORT 图优化后，[插件](../avx2/kernel.cc)在每个投影调用一次 [oneDNN 3.15 矩阵乘法](kernel.hpp)。两个图共用同一库，输出顺序在导出时写入权重。两个插桩图在预填和第一次解码中，每种指令集共执行了 **672** 次真实 oneDNN CPU 矩阵乘法。详细执行记录显示，AVX2 使用 `gemm:jit`，本机原生调度使用 `brg_matmul:avx512_core_vnni`。

| ORT CPU 记录的布局 Gather 输出 | 显式排列 | 折入权重 | 减少 |
|---|---:|---:|---:|
| 26 词元预填 | 4,712,448 B | 1,677,312 B | 3,035,136 B |
| 单词元解码 | 181,248 B | 64,512 B | 116,736 B |

上表按实际执行的节点汇总逻辑输出大小，减少 **64.4%**，已排除词嵌入查表。分配器峰值内存和 DRAM 流量还取决于内存复用及缓存。

第二组实验只导出标准 ONNX 算子，在 ONNX Runtime CPU 1.24.4 中开启 `ORT_ENABLE_ALL`。优化器可以重新融合每个降维投影和上游动态量化。[投影检查程序](../mlas/qfusion.py)对照优化前后全部 168 个投影的输入名、索引表、权重、缩放和零点。每个优化图中的每个投影还必须匹配两条 CPU 执行事件，两次调用各一条。

| 优化后的图 | 节点数 | 全部 Gather | DynamicQuantizeLinear | MatMulIntegerToFloat | DynamicQuantizeMatMul |
|---|---:|---:|---:|---:|---:|
| 原始模型 | 2,237 | 295 | 48 | 118 | 48 |
| 显式排列 | 2,381 | 391 | 96 | 166 | 0 |
| 折入权重 | 2,333 | 367 | 72 | 142 | 24 |

新增的 24 个融合节点在 ORT 内部图中都是 `com.microsoft::DynamicQuantizeMatMul`。供部署的输入文件保持标准 ONNX 格式。检查完成后，脚本移除与机器相关的优化图。

## 精度

- 对[法国首都问题](Qwen.zh-CN.md)，两条 oneDNN 路径都在预填与第一次解码时逐层检查七个张量，包括门控与升维投影的 i32 输出、浮点乘积、两个量化标量、降维输入字节和降维 i32 输出。前三个张量按新顺序对照。两种布局的 **13,188,192** 个元素逐位一致。全部 logits 和 48 个缓存缓冲区均与[未修改 ORT 的实测值](evidence/qwen.json)一致。
- [相同的测试集](../qwen/decode.py)包含一个固定问题和 127 条 BANKING77 提示，共有 5,477 个预填词元。每次最多生成 16 个词元。关闭图优化后，原模型生成 **1,760 个词元**，其中 59 个回答在预算内遇到结束标记。两条 oneDNN 路径上的两种布局，所有词元、logits 和缓存摘要均与原模型相同。[Lean 贪心选择检查器](../mlas/GreedyMain.lean)用原模型每步最后一个位置的 logits 独立核对了全部 1,760 次选择。
- 标准 ONNX 实验中，**在每个优化级别内**，两种修正都在全部 128 条提示上匹配原图，包括所有 logits 和缓存摘要。仅把原图会话从关闭优化切到开启全部优化，**128 条中有 117 条**的生成序列发生变化，全部 128 条的两种摘要都改变。词元总数从 1,760 增至 1,785，两组均有 59 条在预算内结束。[单分数实验](Optimizer.zh-CN.md)在第一条 BANKING77 提示上定位到一个字节的变化，并分别测量了优化开关与单个输出干预的影响。

在不支持 VNNI 的 [QEMU Haswell-v2 用户态模拟环境](evidence/guest.json)中，折叠后的标准 ONNX 模型在两个优化级别下都回答了 “The capital of France is Paris.”。生成过程及 128 个 WikiText 位置的全部 logits 与缓存摘要，均与相同优化级别下[独立记录的显式排列方案](../mlas/QWEN.zh-CN.md)一致。每次运行均由 Lean 核对 8 个生成决策和 128 个教师强制预测。模拟环境直接执行官方 ORT wheel，只用于数值验证。

## 端到端计时

表中两列耗时为完整 `session.run` 的中位数，包含全部 logits 和缓存输出。每一对试验对两个图使用相同的输入。百分比按每一对内的 `100 × (折入权重耗时 / 显式排列耗时 − 1)` 计算。配对百分比的中位数与两列中位数相除得到的比例可以不同。

| CPU 路径 | 阶段 | 显式排列 ms | 折入权重 ms | 配对中位数 | 配对 p10 至 p90 | 更快的组数 |
|---|---|---:|---:|---:|---:|---:|
| oneDNN 限 AVX2 | 预填 | 517.62 | 490.46 | −3.97% | −5.90 至 −2.16% | 38/40 |
| oneDNN 原生 VNNI | 预填 | 402.00 | 380.88 | −4.97% | −6.83 至 −2.57% | 38/40 |
| 标准 ORT 全优化 | 预填 | 629.90 | 589.12 | −6.96% | −10.80 至 −3.01% | 40/40 |
| oneDNN 限 AVX2 | 解码 | 220.68 | 221.76 | +0.07% | −1.72 至 +3.31% | 19/40 |
| oneDNN 原生 VNNI | 解码 | 191.28 | 189.74 | −0.47% | −2.77 至 +1.53% | 24/40 |
| 标准 ORT 全优化 | 解码 | 187.46 | 186.14 | −0.45% | −8.43 至 +8.33% | 23/40 |

[计时脚本](deploy.py)将单一推理线程绑定到同一个逻辑 CPU，本次为 110。两轮分别按相反次序构造会话，轮内交替调用两个图。每轮每阶段先预热四对，再测 20 对。解码使用词元 785 和相同的 26 词元缓存。计时从已加载的无插桩会话开始，结果检查在计时外完成。生成精度另用四个 ORT 线程测试。这台共享主机同时运行其他任务。请在**同一行内比较布局**，不同轮次测得的绝对时间不足以给推理后端排名。

## 形式化边界

[Fold.lean](Fold.lean)证明，通过检查的列置换保持相邻权重对安全性，产生按新次序排列的点积，并可穿过逐元素运算与只依赖整批极值和当前值的量化函数。`OneDNN.Fold.fused` 把这些结果与[权重行布局检查器](../../Quantization/Pair/Order.lean)组合起来，证明直接执行带零点补偿的饱和降维投影时，加宽后的分量可按任意顺序累加。

[检查程序](fold_proof.py)核验 357,826,560 个行布局字节和 **209,190,912** 个上游权重字节。后者由 48 个门控和升维矩阵纵向拼成 43,008 行。把最后一行首字节的最低位翻转后，检查器会拒绝，尽管该列没有移动。Nanoda 独立复核了八个定理根。ONNX 读取、矩阵字节抽取、编译后检查器的运行和物理 CPU 行为仍处于内核证明范围之外。逐元素运算和量化函数需满足模型中的确定性假设。具体浮点实现由上述输入实测检查。

## 部署前检查模型文件

[独立验证器](fold_proof.py)直接接收待部署的折叠模型。它先保存文件快照，根据固定版本的原模型重建显式重排图，比较图结构，再由 Lean 检查两组张量字节。依赖只有 NumPy、ONNX 和仓库工具链。此命令面向上文两种自包含的 Qwen 导出。其他模型系列参见[解码器部署指南](../deploy/README.zh-CN.md)。

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt
python examples/onednn/fold_proof.py /path/to/folded.onnx \
  --cache .work/qwen-cache --report .work/release.json
```

使用新的报告文件路径。检查 oneDNN 导出时加 `--engine dnnl`，缓存齐全后可加 `--offline`。将报告的 `candidate_sha256` 与实际部署文件的哈希比对。这项检查无需加载插件或运行 CPU 推理后端。两种导出均通过。我们在标准导出副本中翻转了第一层门投影矩阵的最后一个字节，验证器按预期拒绝。遇到外置初始化张量时，验证器会直接拒绝，不读取其数据文件。

## 复现

使用 CPython 3.13，在仓库根目录执行，每条命令使用新的输出目录。加 `--lean` 时需要仓库指定的 Lean 工具链。导出经过检查的标准 ONNX 模型无需构建 oneDNN。

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt \
  onnxruntime==1.24.4 pyarrow==23.0.1 tokenizers==0.22.2
cache=.work/qwen-cache
python examples/onednn/portable.py --cache "$cache" --output .work/standard \
  --export-only --lean
```

可以用标准 CPU 提供程序加载 `.work/standard/folded.onnx`。`--export-only` 跳过推理。省略 `--lean` 时只导出图并执行 Python 检查。完整实验需要能原生调度 VNNI 的 Linux x86-64 基准主机，第二条命令前需[构建 oneDNN](README.zh-CN.md)。oneDNN 版本的图还依赖生成的 `kernel.so`。

```sh
python examples/onednn/portable.py --cache "$cache" --output .work/ort-deploy \
  --lean --prompts 128 --workers 3 --pairs 40
python examples/onednn/deploy.py --cache "$cache" --output .work/dnnl-deploy \
  --lean --prompts 128 --isa avx2 native --pairs 40
```

缓存[固定版本的文件](../avx2/assets.json)后，两个脚本都接受 `--offline`。用 `--cpu` 选择允许使用的逻辑 CPU。`--prompts 1 --pairs 4` 可以快速执行所有阶段。`--workers` 只用于并行的 ORT 正确性实验。每个导出模型约占 512 MB，本次带证明的导出使用了约 4 GB 峰值内存。JSON 报告保留模型哈希、统计和原始配对耗时。请将生成的权重及性能分析文件留在本地。[CI 小图](fold_test.py)无需下载模型就能验证图转换和优化器。

要执行[模拟环境验证](guest.py)，按 [MLAS 环境说明](../mlas/README.zh-CN.md)获取固定版本的 QEMU 二进制文件，并将 `QEMU` 指向该文件。脚本在两个独立进程中分别以关闭优化和 ORT 默认优化级别运行标准导出模型。

```sh
python examples/onednn/guest.py --cache "$cache" --graph .work/standard/folded.onnx \
  --qemu "$QEMU" --output .work/folded-guest --jobs 2
```
