# 一个注意力分数如何改变 Qwen 的首词元

[English](Optimizer.md) · [实测结果及前五名 logits](evidence/optimizer.json) · [实验脚本](optimizer.py) · [算术证明](Threshold.lean) · [部署对照](Deployment.zh-CN.md)

[这组测试中的第一条 BANKING77 请求](../qwen/decode.py)有 36 个词元。开启全部优化，Qwen2.5-0.5B-Instruct INT8 的回答以 **“Certainly”** 开头。把一项注意力分数替换成同一模型在另一种编译方式下给出的相邻 float32 值，首词元就变成 **“Yes”**。在下一个整数投影处只改一个字节，也能复现这一变化。把该字节写回，5,469,696 个 logits 和 48 个缓存张量全部逐位恢复。

实验使用 AMD EPYC 9654 上的 ONNX Runtime CPU 1.24.4，以四线程运行原始模型。未加载插件、改写权重或限制指令集。这是[128 条提示的对照实验](Deployment.zh-CN.md)中一个对浮点运算敏感的案例。其他序列变化的原因仍待研究。仅凭词元变化无法判断回答质量。

## 先观察编译器行为

[实验脚本](optimizer.py)先直接加载原始模型，每个会话都使用同一条提示。单独关闭某项优化时，保留 `ORT_ENABLE_ALL`，把对应名称传给 ORT 的 `disabled_optimizers` 参数。

| 原始模型的会话配置 | 首词元 | 编号 |
|---|---|---:|
| 全部优化 | Certainly | 95456 |
| 关闭 `SimplifiedLayerNormFusion` | Yes | 9454 |
| 关闭 `MatMulScaleFusion` | Of | 2124 |
| 两项同时关闭 | Yes | 9454 |
| `ORT_DISABLE_ALL` | Yes | 9454 |

单独关闭 `QuickGeluFusion`、`MatMulIntegerToFloatFusion` 或 `DynamicQuantizeMatMulFusion`，这条提示的所有输出字节都不变。[投影审计](../mlas/qfusion.py)针对开启全部优化和关闭两项优化的两份图，检查全部 168 个投影的激活来源、索引表、权重、尺度和零点。

接下来，脚本根据两份编译结果构建诊断图。48 个归一化位置和 24 个注意力位置各加一个 `Where`，从相同输入下的融合算子与对应子图中选择一路输出。运行诊断图时关闭后续优化。两项优化的四种开关组合均逐字节复现了直接运行原模型的结果。从全优化状态开始，每次只切换一处，有七处会改变首词元。其中六处是归一化，唯一的注意力位置在第 0 层。单独切换这里会得到 “Yes”，其 logits 和缓存与全局关闭优化时的结果不同。

## 从一个分数到一个字节

所有索引从零开始。第 2 个头、查询 5、键 1 处，ORT 的 `FusedMatMul` 给出 `0x43bfe0df`。另一子图执行两次输入缩放、一次转置和一次矩阵乘，得到 `0x43bfe0e0`，高出 **2⁻¹⁵**。只切换这一格分数，保留原图的融合输出投影。

| 相对全优化运行发生变化的元素 | 切换第 0 层全部分数 | 仅切换这一个分数 |
|---|---:|---:|
| 注意力分数 | 12,038 | 1 |
| Softmax 概率 | 8,445 | 6 |
| 上下文浮点数 | 26,868 | 63 |
| 32,256 个 U8 码中的变化数 | 1 | 1 |
| 整数投影输出 | 764 | 764 |
| 缩放后的投影输出 | 764 | 764 |
| 首词元 | Yes | Yes |

三次运行的动态尺度 `s` 均为 `0x3af8da8f`，零点都是 94。只换一个分数时，上下文第 5 行通道 151 从 `0x3c4a3199` 变为 `0x3c4a3191`。原值比 **6.5 × s** 高出 77/16 个局部 float32 间隔，新值比它低 51/16 个间隔。这里一个间隔为 2⁻³⁰。按最近偶数舍入，加上 94 后，量化码就从 **101 变成 100**。权重零点为零，原整数投影减去新投影，896 列的差恰好等于权重矩阵第 151 行。

为直接观察中间量，脚本另接一条标准 ONNX 路径，显式执行 `DynamicQuantizeLinear` 和 `MatMulInteger`。用独立的 int64 计算和缩放检查投影的每个元素。切到显式路径，融合输出逐位不变。从原执行结果出发，只把这一个码写成 100，就能复现单分数干预的结果。反向实验中，先替换一个分数或整层分数，再只写回 101，原 logits 和缓存全部恢复。这些操作是受控干预。正常运行时 ORT 在融合算子内部处理这些码。

实测两路分数在键 0 到 4 有差异，键 5 相同，后面的键都被掩码屏蔽。对五处差异，脚本在完整模型上尝试**全部 32 种子集**。其中 20 次得到 “Yes”，12 次得到 “Certainly”。只换键 1、3、4 中的任意一项都足以改变结果。单独换键 1 会改变首词元，同时换键 0 和 1 又使它恢复。[JSON](evidence/optimizer.json) 中 `combinations[mask].mask` 的第 `i` 位为 1 时，选择键 `i` 的另一种分数。

## 验证范围

- [Threshold.lean](Threshold.lean) 和[生成的证书](threshold.py)以 2⁻¹⁴⁹ 为单位，用整数计算，按最近偶数舍入到 24 位有效数字。对实测的一个 64 维查询和六个键，依次执行融合乘加，能够重现两组分数。一种算法先点积再乘 `0x3dffffff`，另一种先将两个输入分别乘 `0x3eb504f3`。
- 对 32 组分数，先减去最大值，用精确有理数计算 29 阶和 30 阶指数多项式并舍入。按 `((a+b)+(c+d))+(e+f)` 的顺序求六项之和，每次加法都舍入。再乘上舍入后的倒数。两种阶数均逐位重现 **192 个概率**。随后六项点积恢复实测的上下文和量化码。[离线测试](threshold_test.py)另用 60 位十进制指数函数交叉检查。
- Nanoda 检查 14 个定理根，包括捕获的查询、键、概率和全部 896 项输出差。[Lean 贪心选择检查器](../mlas/GreedyMain.lean)核对了 129 行最后位置的 logits，每行 151,936 个，包括重复的对照。完整张量的相等性由运行脚本另行核验。
- 证明覆盖上述有限精度算术和实测值之间的等式。ORT 内部实际采用的归约顺序、实数指数函数、图提取过程和解码器其余各层仍在证明范围之外。多种求值顺序都可能给出相同的观测结果。

## 复现

[离线测试](threshold_test.py)只需 NumPy。静态 Lean 证明无需模型文件。从仓库根目录执行。

```sh
python -m pip install numpy==2.1.3
python examples/onednn/test.py
lake --wfail build Quantization.Linear.Kernel Quantization.Pair.Head Quantization.Rounding
lake env lean -DwarningAsError=true examples/onednn/Threshold.lean
```

完整实验使用 CPython 3.13、仓库指定的 Lean 工具链和一致的 CPU 执行路径。脚本检查特定数值轨迹，其他内核可能触发检查失败。本次峰值常驻内存约 6.3 GiB，使用三份临时图。请使用新的证书目录。

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt \
  onnxruntime==1.24.4 pyarrow==23.0.1 tokenizers==0.22.2
python examples/onednn/optimizer.py --cache .work/qwen-cache \
  --report .work/optimizer.json --lean --artifacts .work/attention
cmp examples/onednn/evidence/optimizer.json .work/optimizer.json
```

缓存好[固定输入](../avx2/assets.json)后可加 `--offline`。省略 `--artifacts` 会在验证完成后清除生成的 `Capture.lean`。文件含一行模型权重，应留在本地。若同时省略 `--lean` 和 `--artifacts`，只运行 CPU 实验，报告会少两项证明记录。
