# 偶行与奇行之间的最小成本配对

[English](README.md)

输入是按行存储的有符号字节矩阵，形状为 `K × N`，令 `m = K / 2`。
每一对的第一行固定为 `2i`，第二行为 `2π(i)+1`。边 `(i,j)` 的成本是满足
`abs(W[2i,t] + W[2j+1,t]) > 128` 的输出列数。两个端点 ±128 都无须修正。
所有输出列共用同一排列。恒等排列对应原始相邻行配对。

## 重放 MiniLM 的 64 字节样本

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

## Lean 检查哪些性质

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
可选测试检查文件 SHA-256、张量类型与形状，再逐字节比对 64 个权重。
默认测试无须下载模型。

```sh
python3 -m pip install -r requirements-model.txt
python3 examples/assignment/check.py --onnx /path/to/model_qint8_avx512_vnni.onnx
```
