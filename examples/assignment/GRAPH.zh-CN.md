# 无需模型权重即可重放的共享重排下界

[English](GRAPH.md) · [完整权重检查](WITNESS.zh-CN.md) · [移动量问题](ORDER.zh-CN.md)

若两行权重至少有一列的有符号和超出 [−128, 128]，所在站点就禁止它们配对。
下列证书只记录**站点编号和行号**。即使不下载模型，也可用 Lean 和 Nanoda
独立重放**这些稀疏图上的三项精确最小值**。

| 模型与不可拆分单位 | 列出的禁边数 | 移动表项数 | 非恒等表数 | 重排站点数 |
|---|---:|---:|---:|---:|
| [Qwen2.5-0.5B-Instruct，激活组](orders/graph-qwen-activation.json) | 386 | 354 | 2 | 76 |
| [Qwen3-0.6B，激活组](orders/graph-qwen3-activation.json) | 1,768 | 639 | 4 | 97 |
| [Qwen3-0.6B，单投影](orders/graph-qwen3-individual.json) | 730 | 637 | 3 | 162 |
| [Helium-1-preview-2B，激活组](orders/graph-helium-activation.json) | 8,208 | 382 | 3 | 72 |
| [Granite-3.0-2B-Instruct，激活组](orders/graph-granite-activation.json) | 0 | 0 | 0 | 0 |

只要矩阵族包含列出的禁边，表中三个下界就成立。额外禁边可能使最优值增大，
也可能导致无解。若要确认特定模型的最优值，还需回到原始权重，核实这些禁边，
并检查达到下界的方案。

## 重放

使用项目指定的 Lean 工具链、lean4export、Nanoda 和 Python 3.13。
以下命令禁用了 Python 第三方包，运行时无需 ONNX Runtime、数值库或匹配求解器。

```sh
A=examples/assignment
python3 -S "$A/graph_witness.py" --theory
for c in qwen-activation qwen3-activation qwen3-individual helium-activation granite-activation
do
  python3 -S "$A/graph_witness.py" "$A/orders/cover-$c.json" "$A/orders/graph-$c.json"
done
```

要在实际权重上复核 Helium，请先安装[模型依赖](../../requirements-model.txt)，
将外部张量文件放在[对应模型](ORDER.zh-CN.md#独立复核)旁边。

```sh
H=/path/to/helium-1-preview-2b-ONNX/onnx/model_int8.onnx
C="$A/orders/cover-helium-activation.json"
python3 "$A/graph_witness.py" "$C" "$A/orders/graph-helium-activation.json" --model "$H"
python3 "$A/check_graph.py" -v
```

指定新的禁边文件路径并加上 `--model FILE --save` 即可生成证书。
`--keep NEW_DIRECTORY` 保留生成的 Lean 源码及证明导出。
每个 K 对应一个禁边块，按顺序保存不重复的三元组 [站点, i, j]，其中 i < j。
站点按原分表证书中该 K 的顺序从零编号。禁边文件包含分表证书的摘要。

## 每个顶点只需一列

[OrderGraph.lean](../../Quantization/Pair/OrderGraph.lean) 为每个顶点分配一列。
第 i 列在第 i 行填 127，在与 i 禁配的行填 2，其余填 0。对不同行 i、j，
只有第 i 列或第 j 列可能超过 128，且禁配时可达 129。因此偶数 K 个顶点的
任意简单图都能用只有三种取值的 K × K 有符号矩阵表示。
`Graph.exact_iff` 证明了用图代表矩阵替换原权重以后，
K ≤ 16,384 且零点为任意 U8 值时，整数硬件语义下能保证精确结果的
排列集合保持不变。图表示本身不限制 K 的上界。

## 两种取值与三种取值的精确最小宽度

[OrderGraphSize.lean](../../Quantization/Pair/OrderGraphSize.lean)
研究两侧各 m ≥ 3 行的完全二分禁配图。若每列至多有两种取值，
即使不同列可选择不同的两个数，**最小列数仍恰好为 m²**。

* 同一列中，冲突两端必须取同一个值。否则，为保证同侧安全，
  每一侧的另一行都只能重复该侧端点的取值。两个与自己相加都安全的值，
  彼此相加也安全，因此矛盾。
* 与自身相加不安全的值，在每一侧至多能出现一次。若一侧用完两种
  这样的值，同侧第三行就没有合法取值。因此每列至多见证一条禁边。
  `Graph.quadratic` 将 m² 条边单射到列。
* `Graph.tight` 为每条边设一列，两端填 127，其余填 0，达到下界。

允许三种取值时，**最小列数降至恰好 m**。即使允许全部有符号字节，
也不能再减少列数。`Graph.linear` 在左侧对角线填 127、其余填 0，
右侧全部填 2。`Graph.minimum` 给出匹配的下界。

1. 若列数少于 m，每行必然在某一列同时与对侧至少两行冲突。
2. 这样的行在该列一定是严格最大值或严格最小值。以正向溢出为例，
   两个邻居彼此安全，和至多为 128，且都与原行冲突，所以原行值大于 64。
   同侧其余各行都更小。对侧每行至少与其中一个邻居安全，因此也更小。
   负向情形同理，阈值为 −64。
3. 每列最多有两个严格极值，少于 m 列就无法容纳全部 2m 行。

这一维数结论针对整数禁配图的表示，不依赖实际权重的分布，也不估算模型压缩率。

## 在图上直接验证可行解

[OrderGraphEdges.lean](../../Quantization/Pair/OrderGraphEdges.lean)
从下界的全部证明条件收集禁边，其中包括逐站点的重排证据。
[OrderGraphReplay.lean](../../Quantization/Pair/OrderGraphReplay.lean)
用这些边定义代表实例。`Graph.sparse_iff` 证明它的无向禁边**恰好**是证书列出的行对。
同一条边被重复引用或反向引用都不影响结果。

证明逐表核验排列及移动量。对每条禁边，在该站点分配到的表中查找
两个端点的逆像，它们除以二的整数商必须不同。检查过程无需展开代表矩阵。
生成的 `OrderReplay.sparse` 给出三个精确最小值、可行排列及站点分配。
两个小型回归样例在交换站点归属后，三个成本都不变，却会引入禁边。
Lean 验证了检查器会拒绝这样的方案。

## 验证边界

[graph_witness.py](graph_witness.py) 为每条禁边构造规范证据，
使用对角值 127 与邻居值 2。`Graph.binds_iff` 将其与实际矩阵中的禁边联系起来。
生成的 `OrderReplay.graph` 将三个下界传递到任意符合禁边条件的真实站点。
上界仍以实际矩阵布局通过验证为前提。读取器沿导出的定理陈述核对禁边集合、
排列和站点归属，再由 Nanoda 检查同一份导出。禁边集合本身无需是最小证书。

未提供 `--model` 时，各宽度均标明 `exact_sparse: true`，整份证书标明
`model_bound: false`。提供模型后，
脚本还会确认模型身份，重新从权重中提取冲突字节，检查证据坐标，
并用 NumPy 检查候选方案的全部权重。若要在内核中独立验证已分配的完整矩阵，
请使用 [witness.py --elide --layouts](WITNESS.zh-CN.md)。
