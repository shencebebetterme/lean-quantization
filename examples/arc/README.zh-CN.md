# 答对题数相同，却有 1,052 道题选择不同

[English](README.md) · [两题证明](Example.lean) · [全量证明记录](evidence/proofs.json) · [部署前检查](../deploy/README.zh-CN.md)

同一份量化 Qwen3 模型的两条 CPU 路径在 ARC-Easy 上都答对了 **918 / 2,376**。逐题核对发现 **1,052** 道题的选择不同，其中 334 道由对变错，334 道由错变对，另有 384 道选了另一个错误答案。

以下两题在原测试集中相邻，正确答案都是 B。各选项的出现次数和总正确数都没有变化。

| ARC-Easy 行号 | ID | 精确 U8 重编码 | 直接 AVX2 | 重排 AVX2 |
|---:|---|---|---|---|
| 1930 | Mercury_400752 | **B** | A | **B** |
| 1931 | Mercury_7233345 | A | **B** | A |

我们在运行后选出这对分差较大的例子。[88 字节独立证明](Example.lean)读取前两条路径的候选分数，证明两次改判。允许两条路径中每个有效选项分数各自变化 **±0.375**，两次改判仍成立。第三条路径来自运行时实测。

## 离线重放

在仓库根目录使用固定的 Lean 工具链和 Python 3.13，无需模型权重、推理运行时或第三方 Python 包。

```sh
lake --wfail build Quantization.Choice
lake env lean -DwarningAsError=true examples/arc/Example.lean
python3 examples/arc/prove.py examples/arc/evidence/q3.bin --split easy
```

省略 `--split` 即可重放全部 3,548 题。`--keep DIR` 保留生成的证明，`--limit 16` 只重放所选部分的前 16 题。每份证明依次通过 Lean 内核、`leanchecker` 和 Nanoda。[导出检查器](binding.py)从送入 Nanoda 的实际定理声明恢复全部输入字节、变化位置、计数和扰动界。

## 逐题对照

同一份导出权重分别做精确重编码和[直接 AVX2 配对](../avx2/kernel.cc)。每次单独处理一道题，关闭 ORT 图优化。原版 ORT 还受 CPU 指令分派影响，参见[原版运行时实验](../mlas/README.zh-CN.md)。

| 导出图 | 子集 | 题数 | 参考 → 直接，正确数 | 改判 | 失 | 得 | 错换错 |
|---|---|---:|---:|---:|---:|---:|---:|
| [Qwen2.5](evidence/qwen.bin) | Challenge | 1,172 | 355 → 281 | 874 | 272 | 198 | 404 |
| | Easy | 2,376 | 845 → 589 | 1,757 | 632 | 376 | 749 |
| | 合计 | 3,548 | 1,200 → 870 | 2,631 | 904 | 574 | 1,153 |
| [Qwen3](evidence/q3.bin) | Challenge | 1,172 | 346 → 344 | 555 | 159 | 157 | 239 |
| | Easy | 2,376 | 918 → 918 | 1,052 | 334 | 334 | 384 |
| | 合计 | 3,548 | 1,264 → 1,262 | 1,607 | 493 | 491 | 623 |
| [Helium](evidence/he.bin) | Challenge | 1,172 | 434 → 415 | 387 | 128 | 109 | 150 |
| | Easy | 2,376 | 1,152 → 1,128 | 655 | 211 | 187 | 257 |
| | 合计 | 3,548 | 1,586 → 1,543 | 1,042 | 339 | 296 | 407 |
| [Granite](evidence/ibm.bin) | Challenge | 1,172 | 550 → 550 | 0 | 0 | 0 | 0 |
| | Easy | 2,376 | 1,472 → 1,472 | 0 | 0 | 0 | 0 |
| | 合计 | 3,548 | 2,022 → 2,022 | 0 | 0 | 0 | 0 |

Granite 是阴性对照。[权重检测](../census/)在其 280 个投影中未检出危险相邻对。直接和重编码两条路径的所有候选分数、末位置全词表摘要都完全一致。前三款模型有些题目虽然选择相同，分数却已经变化。

在实测的 EPYC 9654 上，三款模型各自的标准重排、重排 AVX2、无 Gather 的 `auto` 与精确重编码路径，末位置全词表分数摘要一致。限定 AVX2 的 oneDNN 在 Qwen2.5 上也分别复现了直接和修复两条路径。这些实测结果取决于具体图、执行策略和输入。

Helium 的直接路径在第 246 行出现 A 与 B 并列第一。按索引优先规则选 A。允许正的扰动界就可能改选，故全部题同时成立的最大扰动界为零。

固定同一个模型文件、只改变编译设置的实验见[八种开关组合与最小修正](PASSES.zh-CN.md)。

## 协议和证明边界

采用 [AI2 ARC](https://arxiv.org/abs/1803.05457) 两个测试集，先 Challenge 再 Easy。保留每题 3 至 5 个选项的原始顺序，将正确标签映射为位置，再从 A 开始编号。`Question: {问题}` 单独一行，每个选项按 `A. {文本}` 依次换行，最后以 `Answer:` 结尾。无示例、聊天模板、开头特殊词元或尾随换行。每个答案字母前加一个空格，检查它恰好向上下文追加一个不同词元。只在这些词元中取末位置分数最高者，同分选靠前的选项。每题清空缓存。该协议用于比较同一模型内各路径的行为，不宜与模型卡、自由生成或完整选项似然的测评分数直接比较。

1. [Choices.lean](../mlas/Choices.lean)读取完整末位置词表和本次使用的答案词元编码，校验每个有效选项的分数字、填充和首个最大值。文本分词和推理在证明范围之外。
2. [Choice.lean](../../Quantization/Choice.lean)从成对的 binary32 分数重算每题的分类及迁移集合，并求同时保持两条路径所有选择的最大统一绝对扰动界。扰动以 `2⁻¹⁴⁹` 为单位取整数。所有有限 binary32 值都可表示为这个单位的整数倍。允许扰动后的整数分数超出 binary32 可表示集合。靠前的挑战者必须严格低于赢家，靠后的可以同分。超过界一个单位时，至少一个选择可以改变。

全部题的扰动界约为 Qwen2.5 的 0.0000219345（行 1145）、Qwen3 的 0.000220299（行 2732）和 Granite 的 0.000206470（行 1487），行号从 0 开始。精确整数见[记录](evidence/proofs.json)中的 `radius_units`。这只约束末端候选分数，不能据此推断前面任一层的误差大小。

每份 `.bin` 有 3,548 条记录，每条 44 字节。前四个字节依次为选项数减一、正确位置、重编码赢家和直接路径赢家，均从 0 计。之后是重编码和直接路径各 5 个小端 binary32 分数，用 `0xff7fffff` 填充无效位置。

## 实际运行

在支持 AVX2 的 Linux x86-64 主机安装[固定依赖](../avx2/requirements.txt)。先准备 Qwen2.5 以构建共用的 AVX2 库。下面的小实验运行 Qwen3，每个子集取前 3 题。输出目录需为新目录。

```sh
lake --wfail build
export CACHE="$PWD/.work/avx2/cache" RUN="$PWD/.work/arc-study"
export QWEN="$RUN/qwen-models" MODELS="$RUN/models"
python examples/qwen/run.py prepare --cache "$CACHE" --output "$QWEN"
python examples/deploy/run.py prepare qwen3 --cache "$CACHE" --output "$MODELS/qwen3" --controls --auto
python examples/arc/suite.py q3 --cache "$CACHE" --qwen "$QWEN" --deploy "$MODELS" \
  --output "$RUN/six" --capture --modes recode raw perm safe --limit 3
python examples/arc/report.py q3 --cache "$CACHE" --input "$RUN/six" --output "$RUN/results-six" \
  --modes recode raw perm safe --limit 3 --require-parity --certify
```

[完整实验命令](README.md#run-the-models)含 oneDNN、Helium 和 Granite，建议预留约 100 GiB 磁盘。`--require-parity` 要求受控修复路径与参考相同，受限 oneDNN 与直接 AVX2 相同。原版 ORT 的有符号图按实际输出单列。若开启图优化，请给运行与报告两步都加上 `--optimized` 并分开存储。

数据来自 Allen Institute for AI 的 [ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453)。`evidence/` 中的衍生数据和 `Example.lean` 的两条记录按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。我们保留测试集顺序，将标签映射为选项位置并附加预测和分数。仓库不含题目原文或模型权重。原始数据解析、分词、推理和后端分派仍依赖外部实现。
