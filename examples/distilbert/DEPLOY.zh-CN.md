# 在 AVX2 客户机上运行原版 ORT CPU 包

[English](DEPLOY.md) · [全部分数](evidence/deploy/logits.csv) · [分类变化](evidence/deploy/decisions.json) · [环境、图与证明摘要](evidence/deploy/capture.json)

**在同一 Haswell-v2 客户机上开启 ORT 默认图优化后，相对 U8 导出，标准有符号模型改变了 872 条情感分类中的 458 条。** 其中 408 条变错、50 条变对。两图均保留原有分类头、尺度和去零点后的权重，都不加载自定义算子。[U8 重编码](README.zh-CN.md)消除了有符号权重配对饱和的风险。

| CPU | 图优化 | U8 正确 | S8 正确 | S8 判为负面 | 改判数 |
|---|---|---:|---:|---:|---:|
| QEMU Haswell-v2 | 默认，全部开启 | 786 | 428 | 868 | 458 |
| QEMU Haswell-v2 | 关闭 | 787 | 427 | 867 | 452 |
| 原生 EPYC 9654 | 默认，全部开启 | 787 | 787 | 413 | 0 |
| 原生 EPYC 9654 | 关闭 | 787 | 787 | 415 | 0 |

## 三种对比各自说明什么

- **同一客户机，关闭图优化。** 相对 `recode.onnx`，`full.onnx` 有 406 条变错、46 条变对。原图与重编码图的 1,744 个 binary32 分数字，分别与直接饱和及拆分激活的 [AVX2 对照](../avx2/kernel.cc)逐位相同。有符号模型把 444 条正面样本中的 442 条判为负面。
- **同一图，换 CPU。** 关闭优化时，两次 U8 运行共有 802 个分数字不同，分类相同。两次直接饱和对照共有 1,042 个分数字不同，216 号的分类也不同。这解释了为什么[原生实验](README.zh-CN.md)的两种显式内核相差 451 个分类。
- **同一客户机，切换优化。** 开启全部图优化时，有符号图和无符号图分别改判 7 条。优化后的 U8 图在客户机和原生主机间相差 747 个分数字，只有 [249 号](THRESHOLD.zh-CN.md)改判。部署记录应同时注明批次、CPU 和优化级别。

## 压缩后再次发生饱和

关闭优化时，[有符号压缩图](SIGNED.zh-CN.md)在两台 CPU 上分别恢复了本机 U8 参考图的全部 1,744 个分数字。诊断对照保持索引及其对应的系数、算子和张量形状不变。它把修正权重行和对应的 Gather 索引一起按 K 排序，补零放在末尾，从而产生 32 对不安全的新相邻项。

在 VNNI 主机上，重排后所有分数仍然相同。在客户机上，重排导致 **15 条改判**，其中 6 条变错、9 条变对。正确数从 787 变成了 790，1,744 个分数字却全部变化。只看准确率就会漏掉这种数值不等价。该诊断图仅存在于临时目录。发布 `repair/compact.onnx` 时应保留隔离相邻项的零行，即使在宽位主机上看不到差异。

## 复现

按[主案例](README.zh-CN.md)安装依赖。回放只需固定的验证集、Python 依赖和 Lean。重新实测时可使用本地 `qemu-x86_64` 或[指定的 Debian 静态二进制与摘要](../mlas/README.md#reproduce)。

```sh
python examples/distilbert/deploy.py replay
python examples/distilbert/run.py prepare
python examples/distilbert/signed.py prepare
python examples/distilbert/deploy.py sample --jobs 2 --qemu qemu-x86_64
python examples/distilbert/deploy.py measure --extended --jobs 2 --qemu qemu-x86_64
```

`sample` 先回放分数证明，再在客户机运行六个标准图配置，使用 248–255 与 520–527 两个完整批次，逐一检查 192 个分数字。`measure --extended` 在两台 CPU 上覆盖全部 872 条样本。去掉 `--extended` 只运行关闭优化时的原图、重编码图及两种显式内核对照。发布记录由基础和扩展两组实测合并而成，合并前核对输入、模型字节、CPU 特性和运行时二进制。每个客户机配置各用独立进程。

实测使用 ORT 1.24.4，提交 `2d924974ef`，仅启用 CPU，算子内 4 线程。QEMU 10.0.13 使用用户模式和 `-cpu Haswell-v2`。[CPU 探针](../mlas/cpu.c)核对 AVX2、FMA 可用，AVX-512、VNNI 和 AMX 不可用。[追踪检查器](../mlas/audit.py)将翻译日志中的连续 MLAS 指令片段与 [U8×S8 和 U8×U8 内核](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S)匹配。有符号标准图出现 U8×S8 片段，重编码图出现 U8×U8 片段。

Lean 核验观测分数、类别、成对分类统计和整列分数相等。NumPy 计算分数误差。客机执行、CPUID 和翻译记录属于实测。仅凭翻译日志无法推断动态执行次数，仿真耗时也不能代表物理 Haswell 的性能。
