# 一批输入，数出 i16 饱和次数

[English](README.md) · [计数定理](../../Quantization/Pair/Census.lean) · [动态量化输入](../../Quantization/Pair/CensusInput.lean) · [实测记录](evidence/observations.json)

一行全零输入的线性投影理应输出零。Helium 的一个投影在旧式 x86 路径上却返回了 **−97,182**。读出每行 i32 结果，就能恢复每列发生饱和的乘加对数。计数公式无需读取参考权重，也不需要校准集或标签。

## 检查本地 CPU

在 x86-64 Linux、Python 3.13 环境下从仓库根目录执行。默认样例只有 8 KiB 权重，专门测试正负饱和相互抵消的情况。

```sh
python -m pip install -r requirements-model.txt onnxruntime==1.24.4
python examples/census/run.py --output .work/probe
python examples/census/run.py --model "$MODEL" --output .work/target --require-wide
```

* 为每次运行指定新的私有目录，预留一份投影权重和中间数组的空间。
* `--require-wide` 要求标准 ONNX 路径与宽累加参考一致。通过返回 0，复现窄化误差返回 1，输入无效或两种预测都不匹配则返回 2。
* 支持[部署检查器的静态权重布局](../deploy/README.zh-CN.md)，包括外置文件和重编码后的 U8 权重。要求各投影独占常量，K 是 4 的倍数且不超过 16,384，N 是 16 的倍数。Qwen3 需加 `--ort-extensions`。
* 增加 `--qemu /path/to/qemu-x86_64`，用[未修改的 ORT](../mlas/README.zh-CN.md) 运行 Haswell-v2 指令集对照。对纯有符号权重，还可加 `--library /path/to/kernel.so --dnnl`，用[自定义 AVX2 及 oneDNN](../qwen/README.zh-CN.md)各自复核。
* 增加 `--certify`，可在观测到饱和时调用内核复核受影响的列。若发现问题，尝试[调整部署图](../deploy/README.zh-CN.md)，再对目标后端复测探针和整模型。

## 四份真实导出图

| 模型 | 投影数 | 输出列数 | 受影响列 | 饱和对数 | 每列最多 | 零行最大绝对偏差 |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen2.5 0.5B](evidence/qwen.stock.bin) | 168 | 304,128 | 539 | 715 | 19 | 53,427 |
| [Qwen3 0.6B](evidence/q3.stock.bin) | 196 | 344,064 | 1,737 | 2,283 | 15 | 33,534 |
| [Helium 2B](evidence/he.stock.bin) | 169 | 693,120 | 187 | 526 | 59 | 97,182 |
| [Granite 2B](../deploy/README.md#model-sources) | 280 | 942,080 | 0 | 0 | 0 | 0 |
| 合计 | 813 | 2,283,392 | 2,463 | 3,524 | 59 | 97,182 |

[生成工具](make.py)保留原始 MatMulInteger 节点、完整权重、形状和零点，把探针直接送到各投影的物理 K 顺序。每个动态量化节点的字节、比例和零点都逐项检查。[统计程序](census_report.py)先用观测值还原计数，再与 NumPy 从权重计算的结果逐项核对。

四个源模型的每条路径共输出 **16,894,976** 个整数。原生 EPYC 9654 上的 ORT 1.24.4 与宽累加一致。QEMU Haswell-v2 上相同 ORT 安装包与窄化预测一致。两组均复测了开启与关闭优化的情况。显式 AVX2 和限制为 AVX2 的 oneDNN 3.15 的 813 次矩阵乘也符合窄化预测。三款受影响模型的有符号重排与 `auto` 混合修复均通过两种 CPU、两组优化设置的检查。有符号重排还通过了两条额外的 AVX2 对照。[环境记录](evidence/runtime.json)和[输出摘要](evidence/observations.json)可供复核。

## 为什么乘以 −2 就能读出计数

浮点探针只含 0 和 −255，且至少出现一次 −255。[动态量化](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html)得到比例 1、零点 255，两个字节码分别是 255 和 0。每对激活同时置为高码或低码，故未饱和的配对和与零点补偿都能被 255 整除。两个 i16 端点 −32768 和 32767 除以 255 的余数都为 127。乘以 −2 后取余恰为 1。使用非负余数即可。

```text
饱和对数 mod 255 = (−2 × int64(观测到的 i32 输出)) mod 255
```

[零行判据](../../Quantization/Pair/Census.lean)证明，只要此列危险对少于 255，对全零行输出零，就等价于对所有 U8 激活都正确。恰好 255 时可能失效。样例第一列中，127 对 (64,65) 和 128 对 (−64,−65) 的偏差分别为 −128 和 127，合计为零。把每行激活的范围减至最多 254 对，两个分段输出 32,768 和 127，分别解出 254 和 1。连同锚点行和零行，共需 `2 + ceil(K/508)` 行，分段总数不再要求稀疏。

此结论针对固定相邻配对、无偏置、零点补偿准确、可观察 i32 累加器的算子。宽累加内核在危险权重上也能正确输出零。批量、打包、融合和指令分派都可能影响内核选择，整模型影响见 [ARC](../arc/README.zh-CN.md)。

## 不下载模型，重放 78,433 字节观测和 135 字节边界样例

```sh
lake --wfail build Quantization.Pair.CensusRecords
for key in fixture qwen.stock q3.stock he.stock; do
    python3 examples/census/proof.py "examples/census/evidence/$key.bin"
done
```

每列依次存储两个 u32 坐标、u8 探针长度、u16 预期计数和完整 i32 响应，均为小端。[定理](../../Quantization/Pair/CensusRecords.lean)核对零行余数、分段计数和汇总值。[重放程序](proof.py)从交给 Nanoda 的导出定理逐字节还原输入，并核对五项统计量。[证明记录](evidence/proofs.json)还给出生成的源文件摘要。

内核复核所有保留列。模型来源、文件解析、实际执行、提取是否完整、其他列是否相等由外部工具核对。记录不含模型权重。来源与署名见[模型清单](../deploy/README.md#model-sources)和 [Qwen2.5](../qwen/README.zh-CN.md)。
