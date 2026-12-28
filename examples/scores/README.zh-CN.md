# 重放 BANKING77 每一行打分的首个最大值

[English](README.md)

MiniLM 的 AVX2 实验输出两份 3,080 × 77 的 binary64 余弦相似度矩阵。
Lean 检查 **474,320 个有限分数和 6,160 个分类决策**，证明每一行都选中
第一个达到最大值的类别，并核验两份预测、标签和按原始顺序排列的全部转移 ID。
Nanoda 独立检查导出的证明。

| 从精确整数实现 `recode` 切换到 AVX2 饱和实现 `raw` | 行数 |
| --- | ---: |
| 首个最大值的类别改变 | 54 |
| 由对变错 | 15 |
| 由错变对 | 19 |
| 换成另一错误类别 | 20 |
| 预测正确数 | 2,606 → 2,610 |

[banking77.json](banking77.json) 列出各类转移的全部测试集 ID、两个正确数和
五份输入的哈希。ID 从 0 开始计数。正确数净增 4 的同时有 15 个原本正确的
样本变错。该结论适用于这份测试集和此次固定的类别中心。

## 运行

从仓库根目录运行。重放只需 Python 3.10+ 标准库和仓库锁定的 Lean 工具链。
`lake env` 下须能找到 `leanchecker`、`leanexport` 和 `nanoda_bin`。
工具链就绪后，下面的离线测试无需模型或网络。

```sh
python3 examples/scores/check.py
SCORE_STRESS=1 python3 examples/scores/check.py ReplayTest.test_dense
```

[六个真实样本](sample.json) 覆盖预测不变、由错变对、由对变错和错类切换，
并包含两条路径各自的最小分差。离线证明使用子样本内的位置 0–5。全量重放
命中五个文件哈希时，脚本会与测试集原始 ID 1、3、93、138、305、2231 的记录
逐字节对照。测试还覆盖并列时误选后者、
未获胜项出现非有限值、标签越界、文件截断和多余字节。用现成证明核对文件时，
即使只改动未获胜分数的一个末位，比对也会失败。可选压力测试的每份矩阵含
3,080 行非正分数，包含正负零并列的情形，每一行预测都发生变化。

全量证明读取 [AVX2 实验](../avx2/run.py) 的输出目录 `OUT`。在支持 AVX2 的
Linux 主机上准备 C++17 编译器和 CPython 3.13 虚拟环境后，用下列命令生成
文件并重放。已有五个文件时直接设置 `OUT` 并执行最后一行。

```sh
OUT=.work/avx2/run
python3 -m pip install -r examples/avx2/requirements.txt
python3 examples/avx2/run.py all --output "$OUT"
python3 examples/scores/replay.py "$OUT" --banking77 > "$OUT/scores.json"
```

* `--banking77` 要求标签、两个预测数组、正确数和全部转移 ID 与记录一致。
  BLAS 或平台差异可能影响打分末位，报告会列出五个 SHA-256 值并给出
  `banking77AllBytesMatch`。
* `--exact-bytes` 还要求两份分数矩阵的哈希与记录完全一致。
* `--stability` 为至少有两个类别的数据证明下文的精确扰动界限。
* 省略快照选项可以为新数据生成证明。列数默认 77，可用
  `--classes N` 指定 1 到 256 个类别。
* `--keep NEW_DIR` 将生成的 `ScoreReplay.lean`、Nanoda 实际检查的
  `export.jsonl` 和配置 `nanoda.json` 存入一个新目录。证明含原始数据，
  请将目录放在版本控制之外。

本机重放五份输入文件（共 3,803,800 字节）耗时 36–45 秒，峰值常驻内存约
1 GiB，未计入模型推理时间。
编译和重放使用两个 Lean 线程，默认在完成后清理生成的文件。

## 两条路径分别能容忍多大的分数变化

```sh
python3 examples/scores/replay.py "$OUT" --exact-bytes --stability > "$OUT/stability.json"
```

对于这两份矩阵，**每个坐标独立受到绝对值不超过 0.000001 的有理数扰动**
时，全部 6,160 个预测和完整统计都保持不变。`ScoreReplay.oneMillionth`
覆盖任意正公共分母、每一行、每个类别和两份矩阵，标签固定。具体编译器或
BLAS 实现的误差是否在此范围内，仍需另行验证。

令 ε 为每个坐标允许向上或向下移动的最大绝对误差，以余弦分数为单位。
下表最后两列分别给出每份矩阵全部预测保持不变的充要条件。

| 路径 | 测试集 ID 和类别 | 最小分差 | 任意有理数分数 | 有限 binary64 分数 |
| --- | --- | ---: | ---: | ---: |
| `recode` | 305，类别 11 领先 12 | 14495532507 / 2⁵² | ε ≤ 14495532507 / 2⁵³ | ε < 3623883127 / 2⁵¹ |
| `raw` | 2231，类别 15 领先 19 | 147894341617 / 2⁵³ | ε ≤ 147894341617 / 2⁵⁴ | ε < 73947170809 / 2⁵³ |

两个临界样本中，原赢家的类别下标都较小，因此两边各移动一半分差，即使并列
也保留原赢家。binary64 竞争者必须跨到另一个可表示值。达到首次失败的
binary64 界限时，只要将指定行的两个分数替换为
[banking77.json](banking77.json) 的 `replacements` 位模式，就能改变赢家。
报告中的二进制有理数表示 `numerator / 2^denominatorPower`。`gapAt`
和 `failureAt` 依次记录测试集 ID、赢家下标和竞争者下标。

[ScoreMargin.lean](../../Quantization/ScoreMargin.lean) 分别核验每个赢家之前和
之后最强的竞争类别。设 G 是以 2⁻¹⁰⁷⁴ 为单位的最小分差。只要有一名达到最小
分差的竞争者位于原赢家之前，就取 t=1，否则取 t=0。在单位为 2⁻¹⁰⁷⁴/d 的
网格上，最大安全整数半径是 `floor((d*G - t)/2)`。有限 binary64 模型还用
允许范围之外的两个键，限制未达到失败界限时可以取到的编码。
[ScoreStability.lean](../../Quantization/ScoreStability.lean) 为两种模型分别
构造能推翻原赢家的见证，证明界限不可放宽。这两个见证可以位于不同的行。
[Margins.lean](Margins.lean) 用两组分差相同的三分类分数核验了相反的并列规则。

稳定性重放增加两条 `Sharp` 定理和一条保持汇总不变的通用定理。两侧都满足
百万分之一条件时还导出 `oneMillionth`。读取器直接从导出的命题核对二进制
有理数、并列规则、临界行与类别编号，以及两个替换字。本机包含稳定性证明
的全量重放耗时 86–122 秒，峰值常驻内存约 1.6 GB。可对 `--keep` 保存的目录
单独运行 `lake env nanoda_bin NEW_DIR/nanoda.json < NEW_DIR/export.jsonl`
来重放存档。重新执行完整脚本还会将证明输入和原始文件逐字节核对。

## 输入和证明范围

文件均无头信息，行数等于非空的 `labels.bin` 的字节数。两份矩阵的测试样本
顺序和类别顺序必须相同。

| 文件 | 布局 |
| --- | --- |
| `recode.scores.bin`、`raw.scores.bin` | 按行连续的小端 IEEE-754 binary64，每份 8 × 行数 × 类别数 个字节 |
| `recode.pred.bin`、`raw.pred.bin` | 每行一个无符号字节，存储从 0 开始的预测类别编号 |
| `labels.bin` | 每行一个无符号字节，存储从 0 开始的真实类别编号 |

[Score.lean](../../Quantization/Score.lean) 以 2⁻¹⁰⁷⁴ 为单位，将有限值精确解码成
整数。取原始位模式的低 63 位，再按符号位赋予正负号，所得整数键 `k` 保持数值
顺序。两种零的键均为 0。

[ScorePacked.lean](../../Quantization/ScorePacked.lean) 证明了四次打包比较对于
范围内的候选下标是首个最大值的充要条件。第一次排除所有无穷和 NaN。接下来
两次分别在 `max(k, 0)` 和 `2^63 - 1 + min(k, 0)` 上比较所有类别与候选类别。
最后一次要求下标更小的类别严格劣于候选类别。每个 64 位分量都预留一位，
相减时不会跨分量借位。`accept_iff` 将打包判据与精确解码整数的次序联系起来。

[ScoreCohort.lean](../../Quantization/ScoreCohort.lean) 将上述判据连到逐个读取
8 字节的 `ArgMax.first`。每块最多 40 行，以小端整数保存各行字节。
`by decide +kernel` 在内核中核验预测、标签范围、宽度和统计结果。
`Checked.append` 保证块间的样本编号连续。导出的七个基础根定理覆盖完整核验、
重算后预测数组相等、重算后汇总相等、变化 ID 的充要条件、ID 无重复、
转移守恒和全部计数。

[导出读取器](score_export.py) 从 `ScoreReplay.checked` 的真实命题追踪各块和
每个字面量，还原五个输入文件，逐字节比对并核对汇总的每个字段，再把同一份
证明流交给 Nanoda。关闭固定快照比对时仍执行这一检查。文件比对及来源追溯
在 Lean 之外完成。定理的起点是观测到的分数位模式和标签，证明范围不包括
分词、模型推理、类别中心训练，以及产生这些分数之前的浮点运算。
