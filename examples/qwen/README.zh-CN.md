# Qwen 输入中的两个零，如何改变最终答案

[English](README.md) · [完整数据](qwen.json) · [内核定理](../../Quantization/Pair/Zero.lean) · [原版 ORT](../mlas/QWEN.zh-CN.md) · [oneDNN 寄存器跟踪](../onednn/Qwen.zh-CN.md)

向同一份 [Qwen2.5-0.5B-Instruct 整数量化模型](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/blob/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/onnx/model_int8.onnx) 提问。

> What is the capital of France?

| 运行路径 | 最多生成 16 个词元 |
|---|---|
| 有符号权重直接用 AVX2 配对点积 | The capital of France is the capital of France is the capital of France is the |
| 通道按通过检查的顺序重排 | The capital of France is Paris. **结束** |
| VNNI 主机原图 | The capital of France is Paris. **结束** |

首次分歧在第六个词元，` Paris`（12095）变为 ` the`（279）。在 QEMU Haswell-v2 模拟的 CPU 上，用**未经修改的 ONNX Runtime 1.24.4** 关闭图优化，原图与标准 ONNX 重排图出现了同样的差别。实机上的独立 AVX2 内核和 oneDNN 也产生了相同的两条序列。跨指令集的浮点字节存在差异。

24 层全部运行，后续每步都会用到上一步输出的 48 个键值缓存张量。运行时对激活做 Gather，并提前按同一顺序排列权重行。矩阵乘法次数、权重值、尺度、零点均保持不变。原图有 3,264 个节点，重排图有 3,360 个。

## 整个模型的结果

精确对照把有符号权重及其零点同时加 128，用 U8×U8 乘法保持所有中心化乘积。EPYC 9654 上关闭图优化的原图与此对照得到逐字节一致的输出。

| 部署方式 | 生成序列变化 / 128 | 在 16 步内结束 | 预测正确 / 299,077 | 困惑度 |
|---|---:|---:|---:|---:|
| U8 重编码、原生 VNNI、标准重排图 | 0 | 59 | 79,547 | 102.534 |
| 直接 AVX2 或限制指令集的 oneDNN | 128 | 5 | 33,457 | 1,962.747 |
| 重排后的 AVX2、oneDNN | 0 | 59 | 79,547 | 102.534 |
| 稀疏修正 | 0 | 59 | — | — |
| 只修第 167 号风险点 | 92 | 58 | — | — |
| 只允许第 167 号点饱和 | 128 | 3 | — | — |
| 只修第 21 层的 490 号输出通道 | 128 | 5 | — | — |
| 只允许该通道饱和 | 51 | 55 | — | — |

**自由生成。** 一条固定问题加上 127 条 BANKING77 的公开请求，后者使用统一摘要指令。先按类别顺序各取一条，再对前 50 类各取第二条。采用[固定模板](decode.py)，单条解码，同分选最小 ID，不采样、不加惩罚。结束 ID 151643 和 151645 计入长度。序列完全一致衡量可复现性。摘要内容本身没有人工评分。直接路径有 107、14、4、2、1 条分别在第 1、2、3、4、6 步首次改变。逐层缓存与每步完整 logits 的摘要也保留供核对。

**固定上文。** [WikiText-2 raw 完整测试集](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)保留空行，行间加两个换行符，不加模板和特殊词元。299,078 个词元对应 299,077 次预测。每 128 个输入重置缓存，末尾 69 次也计算，共 2,337 个窗口。每次使用真实前文，用双精度 log-sum-exp 计算平均负对数似然再取指数。困惑度依赖这套分词和上下文约定。

- 直接路径改变 234,614 个最高分词元（78.45%），52,320 个从对变错，6,230 个从错变对。所有窗口的平均损失都上升，增量中位数为 2.958 纳特。
- 原生 VNNI、U8 重编码和三种重排路径的完整 logits 摘要一致。直接 AVX2 与 oneDNN 得到另一份相同的摘要。每条路径覆盖 45,440,563,072 个单精度分数。
- [编译后的 Lean 检查器](../../Quantization/Greedy.lean)读取每个词表分数，按二进制精确值比较，正负零同分。自由生成还验证结束规则。`raw`、`recode`、`safe` 三条路径都通过了全部 128 条请求和 299,077 次预测的检查。其余路径检查首条请求。[完整报告](qwen.json)给出各路径的覆盖范围、输入版本和结果摘要。

## 零点补偿为何来不及

固定问题含 26 个输入词元。第 3 层 MLP 下投影的 4864 × 896 矩阵里只有一对存在风险。第 62 列中，K 维 2246、2247 两个位置的权重是 −7 和 −127。激活字节都等于零点 253，中心化后均为零。这里的层号、行列号和位置都从 0 起算。

```text
未补偿的相邻乘积和   253 × (−7 − 127)   = −33,902
先饱和到 i16                            = −32,768
随后做零点补偿       −32,768 − (−33,902) =  +1,134
```

[Lean 定理](../../Quantization/Pair/Zero.lean)给出临界值。对于所有有符号字节权重，两个实数零在这条路径上都贡献零，当且仅当激活零点不超过 128。对于上面的具体权重，误差是 `max(0, 134z − 32768)`。[具体实例证明](zero.py)覆盖两行完整激活和共享权重列，各 4,864 字节。它确认只有这一对暴露，证明两条路径的完整点积，在扩宽到 i32 后允许任意归约顺序。

| 预填充位置 | 理想点积 | 直接计算 | 单独注入该误差的首词元 |
|---|---:|---:|---|
| 16 | 2 | 1,136 | 785 → 49000 |
| 25 | 6 | 1,140 | 785 → 290 |

第 25 行的 4,864 个激活里只有一个不等于 253。[oneDNN 写入监视点](../onednn/Qwen.zh-CN.md)记录到 1,140。另一组[逐点干预](isolate.py)只开启一个真实可发生的饱和事件。在标准答案前六步的 405 次试验中，只有上面两次改变过首选词元。全部开启时第一个词元反而不变。不同偏差会在下游相互作用。

第 21 层 490 号输出通道集中了 405 次事件中的 343 次，单修该通道仍有 128 条序列变化。单修第 3 层这个点可以回答巴黎，但还有 92 条不同。上述消融基于已经观测到的差异。

## 重排的正确性与最优性

[内核](../avx2/kernel.cc)用无符号激活乘有符号权重，每两个乘积相加后饱和至 i16，再扩宽并扣除零点项。[Lean 证明](../../Quantization/Pair/Scalar.lean)该对所有 U8 输入精确，当且仅当 `−128 ≤ b+c ≤ 128`。部署到其他后端时要核对实际 K 维分组、分块和补偿规则。

| 输入宽度 | 矩阵数 | 总输出列数 | 风险对数变化 | 移动的表项 |
|---:|---:|---:|---:|---:|
| 896 | 144 | 282,624 | 696 → 0 | 335 |
| 4,864 | 24 | 21,504 | 19 → 0 | 19 |

178,913,280 对中原有 715 对存在风险，涉及 123 张矩阵的 539 列。96 个激活 Gather 只需两张表，共 46,080 字节。每个有风险的原始位置对至少要移走一项。即便允许随意交换奇偶位置，我们也达到下界。在每种输入宽度共用一张表的条件下，**最少移动 354 个表项**。这一目标与延迟分别衡量。

[layout.py](layout.py) 对比候选图与确定性变换结果，提取实际索引，按列拼接同宽权重。[qorder](../../Quantization/Pair/Order.lean) 读取新旧两侧各 357,826,560 个有符号字节，检查置换、配对安全与最小移动数。可以用 SciPy 重新求解，结论不依赖求解器的正确性。

## 复现

使用具备 AVX2 的 x86-64 Linux、Python 3.13、Lean、支持 C++17 的 GCC 和 GNU binutils。在仓库根目录运行。串行重放建议至少预留 10 GiB 磁盘和 16 GiB 内存。只加载可信工作目录中的本地库和生成图。[输入清单](../avx2/assets.json)固定修订、长度和 SHA-256。

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r examples/avx2/requirements.txt
export CACHE="$PWD/.work/avx2/cache" OUT="$PWD/.work/qwen"
python examples/qwen/run.py prepare --cache "$CACHE" --output "$OUT"
python examples/qwen/run.py generate --cache "$CACHE" --output "$OUT"
python examples/qwen/run.py wiki --cache "$CACHE" --output "$OUT" --wiki-blocks 1
python examples/qwen/run.py wiki-check --cache "$CACHE" --output "$OUT"
python examples/qwen/report.py --cache "$CACHE" --output "$OUT" "$OUT/quick.json"
```

默认 `generate` 只跑固定问题，`wiki` 默认跑完整语料。`wiki-check` 在三条路径上逐块复跑，匹配每块 logits 的摘要，复用 78 MB 临时文件逐项验证。可以用 `--tmp /dev/shm` 改为内存文件。单独跑一条路径可加 `--modes raw`。

完整实验使用[本地编译的 oneDNN](../onednn/README.md)，换一个新目录运行。CPU 串行运行要数小时。`fetch` 之后可以加 `--offline`。`diagnose` 分别核对全部开启与全部关闭两个对照，并逐个执行单事件干预。`--workers` 是干预试验的并发数。

```sh
export OUT="$PWD/.work/qwen-full"
JOBS=4 examples/onednn/build.sh
qwen_replay() { python examples/qwen/run.py "$@" --cache "$CACHE" --output "$OUT"; }
qwen_replay fetch
qwen_replay prepare --regenerate --onednn-prefix .work/onednn-3.15/install
qwen_replay generate --prompts 128 --modes recode raw safe --check-all
qwen_replay generate --prompts 128 --modes stock perm sparse dnnl dnnl-safe
qwen_replay diagnose --workers 4
python3 examples/qwen/zero.py "$OUT"
qwen_replay ablate --prompts 128
qwen_replay wiki
qwen_replay wiki-check
python examples/qwen/report.py --full --cache "$CACHE" --output "$OUT" "$OUT/report.json"
```

具体点积证书在本地生成包含权重的临时 Lean 模块，经 `leanchecker` 和 Nanoda 复核。请妥善保管运行目录。`--full` 检查样本数、修正与对照的一致性、具体点积证明和三条完整的 Lean 复核记录。

### 核对乱序的 Parquet 输出

刻意反转候选表的行序，每个 Parquet 行组 17 条。在 [lean-apache-arrow](https://github.com/shencebebetterme/lean-apache-arrow) 仓库中使用其 Python 环境，保留相同的绝对路径 `OUT`。

```sh
python scripts/generation_demo.py --input "$OUT" --trace --certify --output "$OUT/arrow-proof"
```

按键恢复列表，找出包括长度差在内的首个差异。两张表变化数量应分别为 128 和 0。

## 证明边界与来源

定理覆盖指定字节内核、布局检查和已采集的决策。还须信任张量提取、图节点与内核的对应关系和工具 I/O。模型浮点算子、分词器、图解析、运行时、编译器、JIT 和处理器均未获得整体正确性证明。干预图用标准 ONNX 整数操作控制饱和位置。[默认优化 ORT 对照](../mlas/QWEN.zh-CN.md)使用单独的基准。融合策略、指令集和分批可能影响结果。

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 标注 Apache-2.0。[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) 来自 PolyAI，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[WikiText](https://huggingface.co/datasets/Salesforce/wikitext) 由 Merity 等根据维基百科整理，许可为 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。本地执行样本选择、分词、切窗与打分，不提交原始语料、模型权重和采集的张量。
