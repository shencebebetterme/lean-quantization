# 在 AVX2 客户机上运行原版 ORT CPU 包

[English](DEPLOY.md) · [全部分数](evidence/deploy/logits.csv) · [分类变化](evidence/deploy/decisions.json) · [环境、图与证明摘要](evidence/deploy/capture.json)

**在同一 Haswell-v2 客户机上，与 U8 导出相比，标准有符号模型改变了 872 条情感分类中的 452 条。** 其中 406 条变错、46 条变对。有符号模型把 867 条判为负面，包含 444 条正面中的 442 条。两份标准模型保留原始的两类输出，量化尺度和去零点权重相同，均不加载自定义算子。

| 图 | CPU | 正确数 | 判为负面 | 同 CPU 上分数逐位相同的对照 |
|---|---|---:|---:|---|
| 有符号 `full.onnx` | QEMU Haswell-v2 | 427 | 867 | AVX2 直接饱和 |
| 无符号 `recode.onnx` | QEMU Haswell-v2 | 787 | 415 | AVX2 拆分激活 |
| 有符号 `full.onnx` | 原生 EPYC 9654 | 787 | 415 | AVX2 拆分激活 |
| 无符号 `recode.onnx` | 原生 EPYC 9654 | 787 | 415 | AVX2 拆分激活 |

[原生实验](README.zh-CN.md)在显式对照内核间测到 451 条变化。将相同的两种 [AVX2 对照](../avx2/kernel.cc)移到客户机后，各自与原版 ORT 上对应图的 1,744 个 binary32 字全部一致。核验时应把对照和目标部署放在同一 CPU 上。跨 CPU 比较时，重编码模型共有 802 个分数字不同，分类一致。两个直接饱和对照共有 1,042 个分数字不同，216 号的分类也不同。该行原生分数约为 (0.096954, 0.106789)，客户机约为 (0.103899, 0.103267)。这里没有假定浮点计算跨 CPU 等价。

## 复现

按[主案例](README.zh-CN.md)安装环境。回放只需固定的验证集数据、Python 依赖和 Lean。重新实测前运行 `run.py prepare` 或 `run.py all`。可使用本地 `qemu-x86_64` 或[提取指定的 Debian 静态二进制文件并检查摘要](../mlas/README.md#reproduce)。

```sh
python examples/distilbert/deploy.py replay
python examples/distilbert/deploy.py measure --jobs 2 --qemu qemu-x86_64
```

客户机上的每张图各用一个独立进程。实测使用 ORT 1.24.4，提交 `2d924974ef`，仅启用 CPU，算子内 4 线程，关闭图优化。QEMU 10.0.13 采用用户模式和 `-cpu Haswell-v2`。[CPU 探针](../mlas/cpu.c)核对 AVX2、FMA 可用，AVX-512、VNNI 和 AMX 不可用。[指令追踪检查器](../mlas/audit.py)将翻译日志中的连续 MLAS 指令片段与 ORT 二进制中的 [U8×S8 和 U8×U8 内核](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S)匹配。饱和指令片段只出现在有符号标准图的追踪中。

Lean 核验观测分数、类别、成对统计和整列分数相等的结论。客户机、CPUID、实际派发和翻译记录属于实测。仅凭翻译日志无法推断动态执行次数，仿真耗时也不能代表物理 Haswell 的性能。
