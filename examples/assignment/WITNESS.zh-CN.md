# 多个激活组共享重排表时，最少要移动多少项？

[English](WITNESS.md) · [移动量问题与证书](ORDER.zh-CN.md) · [完整矩阵重放](PACKED.zh-CN.md) · [无权重重放](GRAPH.zh-CN.md) · [删减 Gather 的 ARC 实测](ELISION.zh-CN.md)

一个站点包含必须使用同一排列的投影。K 相同的任意多个站点可共享重排表。
每张表只计一次移动量，使用者数量不影响成本。[witness.py](witness.py)
对**任意表数和任意站点分配**给出下界。它在少量坐标中取有符号字节，
再证明保留这些字节时，无论怎样补全其余矩阵，成本都不会低于给定数值。

## 已独立重放的下界

| 模型与不可拆分单位 | K | 基础需求 | 下界 | 依赖的不同字节数 | 全部权重字节数 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct，按激活 | 896 | 335 | 335 | 670 | 253,231,104 |
| 同上 | 4864 | 19 | 19 | 38 | 104,595,456 |
| Qwen3-0.6B，按激活 | 1024 | 476 | **478** | 2,338 | 293,601,280 |
| Qwen3-0.6B，按投影 | 1024 | 476 | **476** | 952 | 293,601,280 |
| Qwen3-0.6B，两种单位均可 | 2048 | 127 | 127 | 254 | 58,720,256 |
| 同上 | 3072 | 34 | 34 | 68 | 88,080,384 |
| Helium-1-preview-2B，按激活 | 2560 | 372 | **375** | 8,710 | 1,617,100,800 |
| 同上 | 7040 | 7 | 7 | 14 | 432,537,600 |

[编译版 Lean 验证器](ORDER.zh-CN.md#独立复核)已检查四份证书中达到下界的方案。
把不同 K 的独立最值相加，Qwen2.5 移动 **354** 项，Qwen3 按激活为 **639** 项，
按投影为 **637** 项，Helium 为 **382** 项。改变其余字节后，下界仍成立，
实际最值可能增加，也可能变成无解。

不同字节数按站点、行、列三元组去重。数字仅针对所给证书，其他证书可能更小。
读取 ONNX、核验摘要和检查所选方案的可行性仍会访问全部权重。

## 重排表张数

同一批排列还使非恒等表张数达到最小。每张非恒等表只计一次，编译器可省略恒等表。
即使允许增加总移动量，也无法再减少非恒等表。

| 模型与单位 | 按上表 K 顺序列出的各表移动量 | 最少非恒等表张数 |
|---|---|---:|
| Qwen2.5，按激活 | 335 / 19 | 2 |
| Qwen3，按激活 | (476, 2) / 127 / 34 | 4 |
| Qwen3，按投影 | (476, 0) / 127 / 34 | 3 |
| Helium，按激活 | (373, 2) / 7 | 3 |
| Granite-3.0-2B-Instruct，按激活 | 0 / 0 | 0 |

[OrderWitnessCount.lean](../../Quantization/Pair/OrderWitnessCount.lean)
利用同一批权重坐标证明这些下界。若移动量下界为正，至少需要一张非恒等表。
若存在一行，其每个候选伙伴都被某个无法使用恒等表的站点禁止，单张非恒等表就无法
同时服务这些站点。这适用于 Qwen3 按激活时的 K = 1024 与 Helium 的 K = 2560。
表张数描述需要存储的排列数，实际执行的 Gather 数及延迟取决于部署方式。

## 哪些站点必须重排？

`--elide` 为原始顺序安全的所有站点分配恒等表，同时保持上述两个最优值。
按激活分组并为每个重排站点插入一个 Gather 时，Qwen2.5 可省去 20 个，
Qwen3 可省去 15 个，Helium 可省去 25 个。

| 模型与单位 | 站点数 | 最少重排站点数 | 重排站点的 K 之和 |
|---|---:|---:|---:|
| Qwen2.5，按激活 | 96 | 76 | 119,680 |
| Qwen3，按激活 | 112 | 97 | 164,864 |
| Qwen3，按投影 | 196 | 162 | 231,424 |
| Helium，按激活 | 97 | 72 | 215,680 |
| Granite，按激活 | 160 | 0 | 0 |

[OrderWitnessRoutes.lean](../../Quantization/Pair/OrderWitnessRoutes.lean)
为每个必须重排的站点给出一个原始风险对，由此证明逐站点下界。竞争者可对每个站点
独立选择排列。`Route.Least.weighted` 进一步证明为各站点的重排分配**任意非负整数代价**
时，方案仍然最优。例如，末列以 K 计费，对应常规 U8 Gather 处理一行时写入的字节数。
其他编译器可能折叠或融合 Gather。按投影统计时，同一激活的多个使用者会分别计数。

## 完整验证部署方案的权重

我们对三个[实际运行 ARC 的部署方案](ELISION.zh-CN.md)重放了全部有符号权重。
每个激活组内共享同一排列，原序已经安全的站点使用恒等表。
链接中有各部署计划的摘要及每个 K 对应的布局摘要。

| 模型 | 站点数 | 投影数 | 列分段数 | 权重字节数 |
|---|---:|---:|---:|---:|
| [Qwen2.5](evidence/layout-qwen-activation.json) | 96 | 168 | 120 | 357,826,560 |
| [Qwen3](evidence/layout-qwen3-activation.json) | 112 | 196 | 112 | 440,401,920 |
| [Helium](evidence/layout-helium-activation.json) | 97 | 169 | 126 | 2,049,638,400 |
| 合计 | 305 | 533 | 358 | 2,847,866,880 |

Qwen2.5 直接运行完整流程。Qwen3 和 Helium 先核验原计划的每个站点，
再分别核验变更的 15 和 25 个站点。最后按证书顺序汇总各段，
对照部署计划重新核对原始和改写后的权重摘要、站点归属以及列覆盖。
Helium 的 2560 × 48000 输出投影分为六段。各段使用独立证明，
由读取器关联到同一方案。读者可用自己的重放结果比对公开摘要，仓库不分发模型权重。

[Qwen3 单投影方案](evidence/layout-qwen3-individual.json)也按 K 完成了全量重放。
196 个站点各用一段。该方案在另一种共享约束下检查同样的 440,401,920 个字节，
达到 637 项移动量。上表部署总数只计激活共享方案。

## 运行

用[固定版本的模型文件](ORDER.zh-CN.md#独立复核)，环境与 [packed.py](PACKED.zh-CN.md)
相同。重放无需优化器。Helium 和 Granite 的外部张量文件须与各自的 ONNX 位于同一目录。

```sh
A=examples/assignment
Q=/path/to/qwen05/onnx/model_int8.onnx
Q3=/path/to/Qwen3-0.6B-ONNX/onnx/model_int8.onnx
H=/path/to/helium-1-preview-2b-ONNX/onnx/model_int8.onnx
G=/path/to/granite-3.0-2b-instruct/onnx/model_int8.onnx
python3 "$A/check_witness.py" -v
python3 "$A/witness.py" "$Q" "$A/orders/cover-qwen-activation.json"
python3 "$A/witness.py" "$Q3" "$A/orders/cover-qwen3-activation.json"
python3 "$A/witness.py" "$Q3" "$A/orders/cover-qwen3-individual.json"
python3 "$A/witness.py" "$H" "$A/orders/cover-helium-activation.json"
python3 "$A/witness.py" "$G" "$A/orders/cover-granite-activation.json"
```

添加 `--plan 文件` 可绑定实际部署计划。读取器会检查每个选中站点的节点编号、表编号、
完整顺序、原始和改写后的矩阵摘要、尺寸和初始风险计数，并返回计划文件摘要。
两个命令应使用相同的 `--elide` 设置。

```sh
lake --wfail build qorderdual
mkdir -p .work
python3 "$A/ordercover.py" "$Q3" .work/q3.json --elide \
  --certificates "$A/orders/cover-qwen3-activation.json"
python3 "$A/witness.py" "$Q3" "$A/orders/cover-qwen3-activation.json" \
  --elide --plan .work/q3.json
```

对 Qwen3 添加 `--widths 1024` 可只重放最难的 K。添加 `--layouts` 会使用所分配的共享表，
对每个选中站点的**全部权重字节**生成内核证明，这可能需要数小时。
`--layouts --jobs 4` 可同时处理四个独立站点。默认只运行一个任务。
大型输入下，每个任务应预留数 GiB 内存。
`--keep 新目录` 保留源码、证明导出和 Nanoda 配置。重放文件含有实际权重，
开启 `--layouts` 时还包含完整矩阵，请留在本地。

用上面生成的计划文件复现 Qwen3 的紧凑记录。

```sh
python3 "$A/witness.py" "$Q3" "$A/orders/cover-qwen3-activation.json" \
  --elide --plan .work/q3.json --layouts --jobs 2 --compact > .work/q3.layouts.json
cmp .work/q3.layouts.json "$A/evidence/layout-qwen3-activation.json"
```

`--compact` 仍会核验全部选中权重。它将每个分段简写成 [起始列, 宽度]，
再对按顺序排列的布局记录求摘要。输入为按键排序、无空白的 ASCII JSON，
保留节点编号、行列数、表归属、移动量及原矩阵和改写矩阵的摘要，
不依赖并行任务数和证明声明数。也可以用 `--widths` 只重放一个 K，对比相应组。

## 稀疏证据如何推出全局下界

* [OrderWitness.lean](../../Quantization/Pair/OrderWitness.lean)
  每条记录占六个字节，依次存两个有符号权重、24 位列号和 8 位站点索引。
  若权重和超出 [−128,128]，这两行不能配对。每个有证据的原始行对至少要移动一项。
  将这些行对去重计数，得到基础需求。
* [OrderWitnessStar.lean](../../Quantization/Pair/OrderWitnessStar.lean)
  用两个公共行对把各选中站点连到中心。Qwen3 中，若中心与任一相连站点使用不同表，
  这两个行对都会被重复计费。否则一张表就要承担并集中 476 个行对的需求。
  对行 271 的每一个候选伙伴，至少有一个需要重排的站点禁止该配对，因此还须增加
  一张非恒等表，至少再移动两项。
* [OrderWitnessFamily.lean](../../Quantization/Pair/OrderWitnessFamily.lean)
  用公共需求链接多个站点。Helium 的六个关联站点集合迫使三个不同的额外移动。
  最后一步允许从已有需求之外借行。为避免假定其他位置一定没有新需求，检查器
  同时验证一个不带此限制、少一步的推导。若补全矩阵时出现任一额外需求，
  它已足以补上第三项。
* [OrderWitnessLayout.lean](../../Quantization/Pair/OrderWitnessLayout.lean)
  连接下界与独立核验的重排方案。脚本按输出列将宽矩阵分成每段至多 8192 列。
  每一段必须使用该站点所分配的同一张表。只要各段覆盖原始矩阵的全部列，
  就能推出整张矩阵上该顺序可行。

## 验证边界

生成的 `OrderReplay.checked` 对满足指定坐标约束的任意站点集合证明下界。
`OrderReplay.certified` 的命题包含所提议的排列，验证成本之和，
并在坐标约束和分配方案成立的条件下推出最优性。
`OrderReplay.fewest` 对同一批坐标和排列证明最少非恒等表张数。其他证书若缺少此结论，
`minimum_nonidentity` 字段为 null。使用 `--elide` 时，`OrderReplay.routes`
在命题中写明每个站点的表编号并验证逐站点下界。`distinct_bytes_with_routes`
统计包含这些额外行对在内的全部证据所用的不同字节数。
Lean、leanchecker 和 Nanoda 检查全部生成的定理根。
默认由 NumPy 检查方案在原模型上的可行性。
开启 `--layouts` 后，Lean 与 Nanoda 还逐段核验有符号字节、排列、移动量和饱和点积的精确性。

Python 读取器从导出的定理命题重建见证与重排表，再次读取站点矩阵并核对每个要求的坐标。
完整模式还会把每段的字面量和排列对应到同一份 ONNX 数据及分配方案。ONNX 的站点识别、
文件摘要、列覆盖关系、站点使用的表编号，以及不同证明导出之间的一致性由外部脚本检查。
复现时无需将模型权重提交到仓库。
