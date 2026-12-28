# 零风险前提下，最少要改动多少个重排表项？

[English](ORDER.md) · [最小化残差数](README.zh-CN.md) · [Qwen 推理](../qwen/README.zh-CN.md) · [无权重重放](GRAPH.zh-CN.md) · [删减 Gather 的 ARC 实测](ELISION.zh-CN.md)

给定 K 行有符号字节权重矩阵 W，重排表 p 对两个操作数同时取
`A[p[i]]` 和 `W[p[i], :]`。两个权重行只有在**每一列**都满足
`-128 ≤ W[i,c] + W[j,c] ≤ 128` 时才可安全配对。我们考察饱和 U8×S8 点积
能否对任意激活行给出精确结果，以及满足这一要求的重排表中最少有多少个位置偏离恒等映射。

* [orders.py](orders.py) 固定分组，逐组证明最少移动量或证明无解。
* [ordercover.py](ordercover.py) 允许各组从**任意数量的表**中选表。
  同一张表供多少组复用都只计费一次。Lean 对给定的不可拆分单元证明全局最优，
  竞争方案可以使用不同的表数和任意分组。

移动量不直接度量每个 token 读写的字节数或 Gather 延迟。即使重排表只改变几个位置，
稠密 Gather 仍可能读取整个向量。

## 固定分组

同一激活组内的投影共享激活张量、激活零点和 K。其他策略可以让每个投影单独用表，
也可以让所有相同 K 的投影共用一张表。基础下界先统计至少有一列需要修正的原始相邻对数；
若恰好为 1，则提升到 2，因为排列不可能只改变一个位置。表中数字按组求和。

| 策略 | 投影数 | 组数 | 原序风险项 | 基础下界 | 最少移动 | 严格超出下界的组 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct [按激活](orders/qwen-activation.json) | 168 | 96 | 715 | 658 | **665** | 7 |
| 同模型[按投影](orders/qwen-individual.json) | 168 | 168 | 715 | 697 | **711** | 14 |
| 同模型[按 K](orders/qwen-width.json) | 168 | 2 | 715 | 354 | **354** | 0 |
| Qwen3-0.6B [按激活](orders/qwen3-activation.json) | 196 | 112 | 2,283 | 1,900 | **1,909** | 6 |
| all-MiniLM-L6-v2 VNNI [按激活](orders/mini-activation.json) | 36 | 24 | 85,238 | — | **各组均无解** | — |
| 同模型[按投影](orders/mini-individual.json) | 36 | 36 | 85,238 | — | **各组均无解** | — |
| Xenova MiniLM [按激活](orders/reduced-activation.json) | 36 | 24 | 0 | 0 | **0** | 0 |

风险项按相邻对和输出列计数，一个相邻对可能有多列需要修正。Qwen2.5 中严格超出下界的
七个激活组以节点 343、736、867、1260、1285、2583、3250 为起点。节点 1260 的八个
风险对涉及 16 行，每行在其中都能找到安全伙伴，但至多只能组成七条互不相交的安全边，
最优重排要移动**九项**。节点 2583 和 2587 共享一张表。对于无解的 MiniLM 版本，
[残差求解器](README.zh-CN.md) 已证明按激活分组后仍需 35,487 个非零残差。

## 自由分配重排表

[独立的共享下界重放](WITNESS.zh-CN.md)对 Qwen3 的 K = 1024 仅需 2,338 个不同字节，
对 Helium 的 K = 2560 仅需 8,710 个。也可独立重放每张表在完整矩阵上的可行性。
以下五个方案同时使非恒等表张数最少。表中所用表数包含可省略的恒等表。

给 `ordercover.py` 添加 `--elide`，会为所有原始顺序安全的站点分配恒等表，
重新核验分配方案。输出的计划可传给[部署工具](../deploy/README.zh-CN.md)的
`--method order`。每个受影响的 K 可在计划中多一张恒等表，移动量为零，
部署时无需存储索引张量。[逐站点证明](WITNESS.zh-CN.md#哪些站点必须重排)
同时表明哪些站点无法使用恒等表。

| 不可拆分单元 | 单元数 | 所用表数 | 按 K 的最少移动量 | 总计 |
|---|---:|---:|---|---:|
| [Qwen2.5 激活组](orders/cover-qwen-activation.json) | 96 | 2 | 896 → 335，4864 → 19 | **354** |
| [Qwen3 激活组](orders/cover-qwen3-activation.json) | 112 | 4 | 1024 → 476 + 2，2048 → 127，3072 → 34 | **639** |
| [Qwen3 单投影](orders/cover-qwen3-individual.json) | 196 | 4，含恒等表 | 1024 → 476 + 0，2048 → 127，3072 → 34 | **637** |
| [Helium-1-preview-2B 激活组](orders/cover-helium-activation.json) | 97 | 3 | 2560 → 373 + 2，7040 → 7 | **382** |
| [Granite-3.0-2B-Instruct 激活组](orders/cover-granite-activation.json) | 160 | 两张恒等表 | 2048 → 0，8192 → 0 | **0** |

Qwen3 的 140 个 K = 1024 投影中，第 271 行在所有矩阵上找不到共同的安全伙伴。
可将其中 136 个投影共用一张表，另四个投影属于 [419, 423] 与 [1109, 1113] 两个激活组，
一次对调就够了。若允许同一个激活的消费者分开选表，24 个投影可直接用原序，
其余 116 个投影共用一张表。保持激活组不可拆分的精确代价是多移动两项。

## 重放与求解

在仓库根目录运行。证书只存稀疏变更、下标、整数价格和摘要，权重张量留在本地。
重放需要 NumPy 和 ONNX，求解还用到 NetworkX，加权求解的后备路径需要 SciPy。

```sh
examples/assignment/build_order.sh
python3 -m pip install -r requirements-model.txt
A=examples/assignment
Q=/path/to/qwen05/onnx/model_int8.onnx
Q3=/path/to/Qwen3-0.6B-ONNX/onnx/model_int8.onnx
python3 "$A/orders.py" "$Q" .work/qwen-plan.json \
  --certificates "$A/orders/qwen-activation.json"
python3 "$A/ordercover.py" "$Q3" .work/qwen3-cover.json \
  --certificates "$A/orders/cover-qwen3-activation.json"
python3 -m pip install scipy==1.18.1 networkx==3.7
python3 "$A/orders.py" "$Q" .work/one.json --nodes 1260 \
  --save-certificates .work/one-proof.json --artifacts .work/one-files
python3 "$A/ordercover.py" "$Q3" .work/cover.json \
  --save-certificates .work/cover-proof.json
```

固定分组可选 `--group individual`、`--group width`。自由分表可用
`--unit individual` 将消费者分开。搜索失败只报错。只有通过零倍数对偶证书才会报告无解。
最优解可能不唯一。输出 JSON 的 `groups` 含原始 ONNX 图从零开始计数的 `indices`，
可行组另有 `order`。每个 K 内部单独编号各张表。固定分组汇总中的移动量仅针对可行组。

前端提取主图上静态 int8 二维初始化器作为权重的 MatMulInteger。权重零点须缺省或为
全零的 int8，K 必须为 2 到 16,384 之间的偶数。动态权重和不支持的情况计入 `skipped`。
前端按图顺序拼接输出列，支持外部张量文件。重放分别核对 ONNX 文件和所选权重字节的摘要。
ONNX 解析、摘要、分组及输入满足标量零点的 U8 约定仍在 Lean 之外。本页模型结论针对
这些权重矩阵和指定硬件递推。[实际部署路径](../avx2/lower.py) 另查类型和图适用范围。

### Helium-1-preview-2B 的两种检查

把匹配版本的 `model_int8.onnx_data` 放在 ONNX 文件旁边。
[第一份证书](orders/cover-helium-activation.json) 对 97 个激活组的任意分表证明全局最优。
[第二份](orders/helium-tables.json) 固定选定的三个分组，逐组验证实际改写权重和最少移动量。
第二条命令还可以导出编译器重写结果的独立检查输入，需指定新的导出目录。

```sh
A=examples/assignment
H=/path/to/helium-1-preview-2b-ONNX/onnx/model_int8.onnx
python3 "$A/ordercover.py" "$H" .work/he-cover.json \
  --certificates "$A/orders/cover-helium-activation.json"
python3 "$A/orders.py" "$H" .work/he-tables.json --group partition \
  --certificates "$A/orders/helium-tables.json" --artifacts .work/he-bytes
T=.work/he-bytes/46
.lake/build/bin/qorderdual "$T/original.s8" "$T/rewritten.s8" "$T/proof.json"
```

将第二个二进制路径换成编译器实际生成的同列序、行主序字节，即可独立核对。
大表对应 2,560 × 624,000 个有符号字节，142 个投影有 372 个原始风险对，但至少要移动
**373** 项。第 358 行在 744 个风险行里没有可行伙伴，于是引入原始第 993 对，
取其中的第 1987 行与第 358 行配对。第二张表为 [428, 432, 436] 激活组移动两项。
第三张表供 24 个 K = 7040 的投影复用，移动七项。要直接从模型重新求解，把第一条
Python 命令的 `--certificates` 选项换成 `--save-certificates FILE`。

## Lean 究竟证明了什么

[OrderDual.lean](../../Quantization/Pair/OrderDual.lean) 允许 K 行的任意排列，奇偶位置
都可以移动。D 为非负整数。保留原相邻对的安全边价格为零，跨原始对的安全边价格为 D。
后一类边至少强制一个位置发生变化。反过来，可以沿原匹配和候选完美匹配的交替环定向，
保留所有未变的相邻对，并在每个变化的原始对里保留一个位置。Lean 直接验证最终排列。

每条安全边都必须满足

```text
y[i] + y[j] + sum(z[S] for S containing exactly one of i or j)
  <= (0 if i // 2 == j // 2 else D).
```

顶点价格 y 为整数，奇集的割价格 z 非负。完美匹配至少穿过每个奇割一次，
故 `sum(y) + sum(z)` 是 D 乘以移动项数的下界。当 D 为正时，下界取等便证明最优性。
D 为零而对偶值为正时，可以排除所有安全排列。把每个顶点所属的割价格全部算入端点上界，
若两个端点的上界均不超过 D/2，即可免查这条跨对边。`verifyBounds_iff` 证明这种剪枝
等价于完整的逐边约束。

[zero_cost.py](zero_cost.py) 优先在原始风险对涉及的行内做匹配。有缺口时，尝试从
未动过的安全对借行。设原序有 r 个风险对，在其诱导子图中删除 S 后有 o 个奇连通分量。
可取 D = 2，将 S 外所有风险行的顶点价格置为一，每个奇连通分量的割价格也置为一，
得到 `2r + o - |S|` 的对偶值。若整个图存在 Tutte 障碍，则取 D = 0，给 S 中各顶点
价格 −1，奇分量的割价格为一。后备路径求解分数匹配线性规划，追加违反的奇割，再恢复整数价格。
该路径可能需要平方级存储。求解器、数值容差、匹配算法都不属于正确性证明的假设。

`exact_iff` 证明即使给定任一固定 U8 零点，安全排列仍恰好等价于对所有 U8 激活行及
所有加宽顺序都得到精确中心化点积。`pulse_error` 计算仅选中两字节为 255 的输入行的
精确误差。`counterexample` 证明无解时任一候选排列都有这样的行和输出列，
使所有零点都出错。`from_bytes` 将固定组检查关联到实际改写后的权重字节。

### 任意分表的总移动下界

[OrderCover.lean](../../Quantization/Pair/OrderCover.lean) 对任意一组表的移动量求和。
各单元的风险对并集给出下界。Qwen3 在 K = 1024 下选第 4 个激活组作为中心，与它至少
共享两个风险对的组覆盖全部 476 个风险对。若其中有组与中心用不同的表，至少有两个
共享对会重复计费。否则同一张表就得移动 476 项。即使只看有原始风险的激活组，
第 271 行仍是孤点，故另一张非恒等表至少还要移动两项。`Cover.optimal_exact`
证明任意分表都不能再减少移动量。

[OrderClauses.lean](../../Quantization/Pair/OrderClauses.lean) 处理 Helium 更强的下界。
每个标号是一个原始对的编号。约束内的单元按顺序连成一组，除最后一个以外，
每个单元都与某个后续单元共享一个由该约束指定的风险对。若这些标号都只支付一次移动代价，
则这些单元必定同表。只要能找到一行在这组单元中没有共同伙伴，就得到矛盾。
受限约束允许从风险并集外借行，借用也会在并集外产生一项额外移动。

在 K = 2560 时，并集包含 372 个风险对。前两条约束要求 {179, 639} 和 {412, 639}
各至少有一个标号被重复计费。若 639 未重复，则 179 和 412 都必须重复计费，
关于第 358 行的受限约束还会再强制一项额外移动。若 639 已重复，另外三组标号
{345, 412, 703}、{179, 610, 703, 822, 1238}、{179, 345, 412} 没有共同元素，
也均不含 639，至少还要两项额外移动。`Cover.verify_optimal` 核查这些推理和候选表。
[cover_search.py](cover_search.py) 搜索连通分量并删除冗余标号，默认搜索深度为三项额外移动。
求解器按 K 尝试一张表或两张表。下界证明允许任意数量的表。搜索失败不能用来证明无解。

### 原生接口

```sh
.lake/build/bin/qorderdual ORIGINAL.s8 REWRITTEN.s8 PROOF.json
.lake/build/bin/qorderdual --refute ORIGINAL.s8 PROOF.json
.lake/build/bin/qorderdual --cover SITES.s8 PROOF.json
```

前两种模式读取一张 K×N 行主序有符号字节矩阵。证书为固定分组记录中的 `proof`，
包含整数 `k`、`n`、`scale`，稀疏的 `vertex` 对 [下标, 价格]，带 `price`、`members`
的 `cuts`，以及 `moves` 对 [位置, 源行]。省略的价格默认为零，未提及的位置不变。
无解模式要求 `scale` 为零、`moves` 为空。多表模式将各单元的完整行主序矩阵依次拼成
一个文件，证书含 `k`、`sites` 中的 [列数, 表号]、`tables` 中各表的变更列表，
以及为空或 [中心单元号, 孤立行号] 的 `star`。若 `star` 为空，可以提供
`clauses` 的 [深度, 约束列表]。每条约束包括 `labels`、`chain`、`row` 和
`restricted`。Python 工具可用 `--artifacts` 导出这些输入。多表检查器对每个原始矩阵
检查所选顺序，图的序列化和导出的重写结果还须另行验证。

## 独立复核

```sh
python3 examples/assignment/check_orders.py -v
python3 examples/assignment/replay_examples.py
ORDER_MODELS=/path/to/cache ORDER_BIG_MODELS=/path/to/cache \
  python3 examples/assignment/check_orders.py -v
```

小规模测试对所有四行图及最多十行的随机图穷举位置分配，并故意篡改割、排列、约束、
改写字节和外部数据。可选缓存布局见 [check_orders.py](check_orders.py)。
`ORDER_MODELS` 对应 [Qwen2.5 和两个 MiniLM 版本](../avx2/assets.json) 及
[Qwen3](https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/blob/79346d370dfae34801d26993fda9ae2372900fd0/onnx/model_int8.onnx)。
`ORDER_BIG_MODELS` 对应
[Helium](https://huggingface.co/onnx-community/helium-1-preview-2b-ONNX/tree/5b88bc7be2c5c27399bf340fd52a0cf9f4cb2d0e/onnx)
和 [Granite](https://huggingface.co/onnx-community/granite-3.0-2b-instruct/tree/866e8f6898560676ec315f05143765391c2e50b7/onnx)。
每份证书以 SHA-256 固定模型文件和所选权重。

[ZeroProof.lean](ZeroProof.lean) 验证 Qwen2.5 基础下界为二、实际要移三项的切片，
以及 MiniLM 每行有两个伙伴仍无完美匹配的切片，并证明后者仅用顶点价格无法证明无解。
[CoverProof.lean](CoverProof.lean) 验证两张 Qwen3 切片的并集下界为二、分表最少为四。
[ClauseProof.lean](ClauseProof.lean) 验证从 Helium 真实列拼出的两张小矩阵，需要额外借行，
因而最少移动五项。以上小例由 Lean 内核与 Nanoda 重放。表中数字来自编译后的 Lean 检查器。
[完整矩阵的双内核重放](PACKED.zh-CN.md)另覆盖两个 Qwen 导出和两个 MiniLM 导出中
全部 256 个激活组的每个投影，包括 13 个严格最优样例与 24 个无解组。
