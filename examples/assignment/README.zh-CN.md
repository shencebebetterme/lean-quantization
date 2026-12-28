# 有符号权重的行配对最优性证书

[English](README.md) · [零风险下的最少移动量](ORDER.zh-CN.md)

## 完整 MiniLM 模型

[24 份证书](minilm/) 覆盖指定版本 all-MiniLM-L6-v2 ONNX 模型的全部 36 个常量权重
MatMulInteger 节点。每个投影允许任意行配对。激活、激活零点和 K 维度相同的节点共用
一个行顺序，因而查询、键和值三路投影可共用一次激活 Gather。点积的**两个操作数**
都须应用相同的重排。

| 六层模型中的投影 | 每组 K × 合并后的 N | 相邻配对修正数 | 已验证最小值 |
| --- | ---: | ---: | ---: |
| 查询、键、值合并 | 384 × 1152 | 28,635 | 13,371 |
| 注意力输出 | 384 × 384 | 9,527 | 1,875 |
| 前馈扩维 | 384 × 1536 | 39,647 | 20,026 |
| 前馈降维 | 1536 × 384 | 7,429 | 215 |
| **合计** | | **85,238** | **35,487** |

非零残差减少 49,751 项，降幅为 58.37%。这里统计权重中的非零项，尚未乘以激活批次大小。
该目标不涵盖耗时、访存、其他指令方案或改变分组策略后的结果。

在仓库根目录运行。默认重放使用仓库内的证书和[指定版本的本地模型](#核对本地模型来源)，
无须安装 SciPy 或 NetworkX。

```sh
lake --wfail build qassign
python3 -m pip install -r requirements-model.txt
MODEL=/path/to/model_qint8_avx512_vnni.onnx
python3 examples/assignment/general.py "$MODEL" .work/pair/plan.json
```

[general.py](general.py) 核对模型摘要，按输出列拼接权重并与每个原始矩阵比对，
然后逐组调用编译后的 Lean 检查器。脚本另用 NumPy 在各原始矩阵上重新统计相邻顺序和
所选顺序的修正数。JSON 计划的 `groups` 数组包含按图中顺序记录的零基 ONNX 节点
`indices`、经检查的 K 轴排列 `order`、维度、成本、对偶值，以及拼接权重和证书的
SHA-256 摘要。首个节点的索引同时标识组和证书文件。

### 共用激活重排的代价

若允许 36 个投影各自选择重排，查询、键、值的修正总数从 13,371 降到 5,852。
其余 18 个矩阵使用相同的重排和证书，独立方案的全模型最小值为 **27,968**。
共用顺序少用 12 个重排，但会多出 7,519 个非零残差。这项对照分析的是分组策略。
要使用独立方案，后端须支持查询、键、值分别重排。

```sh
python3 examples/assignment/general.py "$MODEL" .work/pair/independent.json --independent
```

这个对照只需[额外 18 份证书](minilm/independent/)。可选模型测试会重放两种方案，
并核对它们是否覆盖相同的 36 个节点。

### 一般图配对证书

```sh
.lake/build/bin/qassign --general WEIGHTS.bin CERT.txt
```

`WEIGHTS.bin` 包含按行存储的 K × N 个有符号字节。文本证书前三行依次为
`K N D`（D 为正整数尺度）、按配对顺序列出的 K 个行索引、K 个有符号整数顶点势。
其余每行包含一个非负整数价格，一个空格和一个长度为 K 的奇集位图。第 i 位表示第 i
行是否属于该集合。[OddCut.lean](OddCut.lean) 中的小例子对应下列证书。

```text
6 9 1
0 1 2 3 4 5
0 0 0 0 0 0
1 111000
```

[AssignmentMatching.lean](../../Quantization/AssignmentMatching.lean)
证明了检查器通过的充要条件。输入维度正确，匹配必须覆盖每个顶点恰好一次且达到可行下界。
C(i,j) 表示两行有符号权重相加后绝对值超过 128 的输出列数。对所有不同的 i、j，
检查器验证

```text
y[i] + y[j] + 所有只含 i、j 之一的集合的价格之和 ≤ D × C(i,j)。
```

任何完美匹配都恰好使用每个顶点一次，而且至少跨过每个奇集一次。
因此 `sum(y) + sum(price)` 是任意完美匹配成本乘以 D 之后的下界。
所选匹配达到该下界即证明最优。借助对称性，检查器只需验证每个成本矩阵的一个三角区，
24 组合计覆盖 8,396,928 条不同的边。非正下界可直接通过。

* `accept_optimal` 证明任意完美匹配中的最小性。`accept_le_split` 可与任意偶行、奇行之间的配对比较。
* `accept_sparse_minimum` 允许其他方案改变一对中的任一权重或同时改变两个。
  只要扣除逐项残差后的主权重对是安全的，其非零残差数就不会少于所选方案。
* `accept_qkv_minimum` 在明确的按列拼接条件下，证明了三个投影共用一个重排时的最优性。
* [OddCut.lean](OddCut.lean) 证明了两个零成本三角形带来的严格差距。
  单靠顶点势最多只能给出零下界，真实最优值为一。
  [check.py](check.py) 的篡改测试还展示了省略奇数性检查会导致错误接受的偶集反例。

全模型结果来自已证明正确的 Lean 检查器的编译执行。解析 ONNX 与证书文本、拼接矩阵和
执行本机代码的过程在 Lean 内核之外。下述嵌入式小样本由内核直接计算验证。

### 重新生成证书

可选的[生成程序](solve.py) 从全部 K 行上的无不动点指派出发，将两个方向的对偶不等式相加，
得到 D = 2 的无向顶点势，再在稀疏子图中寻找完美匹配。若仍有缺口，就选择取等边组成的图中
顶点数为奇数的连通分量，提高其价格直至有新边取等。这个启发式方法在 24 组上均成功，
其中 5 组共用到 7 个奇集。在其他输入上可能无法生成证书。Lean 独立验证完整图的所有边。

```sh
# 已在 CPython 3.13 和 requirements-model.txt 指定环境中测试
python3 -m pip install scipy==1.18.1 networkx==3.7
python3 examples/assignment/general.py "$MODEL" .work/pair/fresh.json \
  --generate .work/pair/certificates
```

## 偶行与奇行之间的最小成本配对

输入是按行存储的有符号字节矩阵，形状为 `K × N`，令 `m = K / 2`。
每一对的第一行固定为 `2i`，第二行为 `2π(i)+1`。边 `(i,j)` 的成本是满足
`abs(W[2i,t] + W[2j+1,t]) > 128` 的输出列数。两个端点 ±128 都无须修正。
所有输出列共用同一排列。恒等排列对应原始相邻行配对。

### 重放 MiniLM 的 64 字节样本

在仓库根目录使用项目指定的 Lean 工具链运行下列命令。

```sh
lake --wfail build qassign
lake env lean -DwarningAsError=true --run examples/assignment/MiniLM.lean .work/pair
.lake/build/bin/qassign .work/pair/weights.bin .work/pair/certificate.txt
python3 examples/assignment/check.py
```

Lean 内核首先检查样本和最小性证明，随后脚本将证明中使用的字节与证书向量写入文件。
命令行验证器会输出

```json
{"cost":1,"dual":1,"identity_cost":3,"k":8,"n":8,"optimal":true}
```

`certificate.txt` 的四行依次为 `K N`、从零编号的排列 π、整数势 u 和 v。
每个向量恰有 m 项。`weights.bin` 恰含 K·N 个补码字节，无文件头，无填充。
退出码 1 表示证书未通过，退出码 2 表示输入、形状或文件错误。

```text
8 8
0 2 3 1
1 1 0 1
0 -1 -1 0
```

这个小样本特意保留了一个容易被忽略的约束。成本矩阵的每一行和每一列都有零，
但第 0、1、3 行要想避开修正，都只能选择第 1、2 列。三个位置争用两个选择，
因此至少需要一次修正。给出的证书恰好达到这个下界。

```text
1 0 0 1
1 0 0 1
0 0 0 0
1 0 1 2
```

同一权重允许自由配对时，选取 (0,2)、(1,7)、(3,5)、(4,6) 成本为 **零**。
[MiniLM.lean](MiniLM.lean) 也证明了这个反例，说明上述最优性仅适用于偶行和奇行之间的配对。

仓库的 Nanoda 重放覆盖库定理。以下命令另用独立内核重放所有内嵌样本，
包括[多表共享的最优性证明](ORDER.zh-CN.md)。

```sh
python3 examples/assignment/replay_examples.py
```

### Lean 检查哪些性质

[Assignment.lean](../../Quantization/Assignment.lean) 的
`optimal_of_certificate` 对任意自然数成本成立。对每条边均要求
`u[i] + v[j] ≤ C[i,j]`，被选中的边还需取等。每个可行排列都恰好使用每个势一次，
所以 `sum(u) + sum(v)` 是任意配对总成本的下界。
`Permutation.order_perm` 证明交错排列仍恰好访问每个 K 轴索引一次。
应用时须同步调整激活和权重的顺序。

`accept_iff` 证明可执行检查与有符号字节上的数学定义、维度、排列、取等条件和全部
不等式等价。检查器先符号扩展再加法，对选中边进行精确计数。
其他边达到所需下界后即停止扫描，非正下界可直接通过。验证时无须额外成本矩阵或求解器。
`accept_optimal` 和 `accept_totals` 给出最小性和输出数值之间的关系。
目标函数统计修正次数，不计入打包、访存和实际运行时间。

内核证明从嵌入的字节开始。读取 ONNX、解析文本证书、输出 JSON 和运行编译后的程序
属于证明之外的环节。[check.py](check.py) 包含保持**全部选中边取等**的篡改测试、
m 至 6 的排列枚举、65,536 个有符号字节组合和 1536 × 384 压力测试。

## 核对本地模型来源

样本取自 [all-MiniLM-L6-v2 版本 1110a243](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx)
的常量 `onnx::MatMul_977_quantized`，使用从零开始、左闭右开的切片 `[0:8, 260:268]`。
可选测试检查文件 SHA-256、张量类型与形状，逐字节比对 64 个权重，再重放两种全模型分组方案。
默认测试无须下载模型。

```sh
python3 -m pip install -r requirements-model.txt
python3 examples/assignment/check.py --onnx /path/to/model_qint8_avx512_vnni.onnx
```
