# 从微调好的 DistilBERT 导出可核验的 ONNX 分类器

[English](README.md) · [全部 logits](evidence/logits.csv) · [逐组对照](evidence/decisions.json) · [模型和证书摘要](evidence/capture.json) · [逐层对照](LAYERS.zh-CN.md)

在同一台机器上，**只改变整数点积实现，872 条情感分类中有 451 条改变了结论**。其中 405 条从正确变为错误，46 条从错误变为正确。直接使用 AVX2 饱和指令的路径把 866 条判为负面，444 条真实正面中错判了 441 条。将权重和零点同时平移 128 后，标准 ONNX 导出的 1,744 个分数与 VNNI 全部逐字节一致。

在 [Haswell-v2 客户机上用原版 ORT](DEPLOY.zh-CN.md) 运行两张标准图，默认图优化下，原始有符号模型与重编码模型相差 **458** 条分类。关闭优化时相差 **452** 条，两图分别与客户机上各自的对照内核分数逐位相同。

## 实测设置和结果

使用[经过 SST-2 微调的英文 DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13/onnx)和[完整 GLUE SST-2 验证集](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2)。[输入清单](assets.json)固定了模型、词表、类别顺序和验证集。沿用模型自己学到的分类头，无需训练或校准。按 ID 顺序每批 8 条，共 109 批。右侧补齐至 64 个 token，最长样本含特殊符号共 55 个 token，无截断。

在 AMD EPYC 9654 上运行 ONNX Runtime 1.24.4 CPU，使用四个算子内线程，关闭图优化。两次 oneDNN 对照复用同一份 [ORT 算子](../avx2/kernel.cc)和 [oneDNN 3.15 封装](../onednn/kernel.hpp)，分别限制指令集。两次都核对了全部 4,142 条矩阵乘调用记录。这重现了[已有文档说明的饱和风险](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection)，不能据此推断所有 AVX2 后端都会出现同样的退化。

| 路径 | 正确数 | 准确率 | 相对 FP32 改判 | 相对 VNNI 改判 | 相对 FP32 最大绝对分数差 |
|---|---:|---:|---:|---:|---:|
| 原始 FP32 | 794 | 91.06% | 0 | 19 | 0 |
| 全范围 INT8，oneDNN AVX512_CORE_VNNI | 787 | 90.25% | 19 | 0 | 2.5540 |
| 全范围 INT8，本机原版 ORT | 787 | 90.25% | 19 | 0 | 2.5540 |
| 全范围 INT8，oneDNN AVX2 | 428 | 49.08% | 458 | 451 | 4.7867 |
| 全范围 INT8，显式 AVX2 饱和指令 | 428 | 49.08% | 458 | 451 | 4.7867 |
| U8 重编码，原版 ORT | 787 | 90.25% | 19 | 0 | 2.5540 |
| 拆分激活，AVX2 | 787 | 90.25% | 19 | 0 | 2.5540 |
| 缩小权重量化范围，原版 ORT 或 AVX2 | 785 | 90.02% | 15 | 20 | 2.4890 |

全范围下，VNNI、本机原版 ORT、U8 重编码与激活拆分四组的完整输出相同。oneDNN AVX2 与显式饱和指令的输出相同。缩小量化范围后的两组输出也相同。

**实际部署使用 `recode.onnx`。** 它只使用标准 ONNX 算子，分类输出仍为两列，权重和零点同时加 128，原始量化尺度不变。请核对目标后端的 U8×U8 路径能避免二元和饱和。`full-raw.onnx` 等含自定义算子的文件用于实验对照。

## 在仓库根目录运行

快速复核仅下载 72,819 字节的 Parquet 验证集，检查 26 组输出与 58 组对比，无需模型权重、AVX2 或 oneDNN。使用 Python 3.13 和仓库指定的 Lean 工具链。

```sh
python3.13 -m venv .work/sst-env
source .work/sst-env/bin/activate
python -m pip install --only-binary=:all: -r examples/distilbert/requirements.txt
# 仅核验主案例
python examples/distilbert/run.py replay
# 运行离线测试，核验六张分数表和单个浮点数干预
examples/distilbert/check.sh
```

重新导出并实测需要支持 AVX2 的 Linux x86-64 主机、C++17 编译器、objdump，并在 `.work/distilbert` 下预留几 GB 空间。生成的 ONNX 文件和权重证书包含模型数据，请留在本地。

```sh
python examples/distilbert/run.py all
```

默认执行 24 次全验证集评估。要额外复现两组 oneDNN 对照，在支持 AVX-512 VNNI 的主机使用[固定版本的 CPU 构建](../onednn/build.sh)。

```sh
JOBS=4 examples/onednn/build.sh
python examples/distilbert/run.py all --onednn-prefix .work/onednn-3.15/install
```

可以分开运行 `fetch`、`prepare`、`recode`、`measure`。`prepare` 接受 `--onednn-prefix`。通过 `--cache DIR`、`--offline` 和 `--out DIR` 复用输入或隔离实验。再次运行 `recode` 会用两张图重新核对已有证书。使用 `replay --evidence DIR/evidence` 复核自己生成的输出，默认输出目录为 `.work/distilbert/run`。如 Lake 路径中有 `leanexport` 与 `nanoda_bin`，加上 `--nanoda` 可运行 leanchecker 并通过独立内核复核。

[有符号权重导出](SIGNED.zh-CN.md)适用于需要 U8×S8 的部署环境。三种完整修复都保留全部分数。更小的图在 CPU 上也可能更慢。实测包含存储、额外乘加与配对延迟。

## 误差来自哪里

[导出程序](graphs.py)启用符号形状自动合并并关闭预处理优化。ORT 的 `quantize_dynamic` 采用 QInt8 逐通道权重，仅选择右侧常量的 MatMul。ORT 把两个 Gemm 都转换为 MatMul 和偏置加法。由此共有 36 个编码器投影、两个分类头投影和 26 个动态激活量化器。两端均为运行时输入的注意力乘积保留浮点计算。实验用 AVX2 内核按 16 列分块，临时给末层添加 14 个零列并在重标定前裁去。三份标准导出都保留原始两列，统计数字排除补齐部分。

对于相邻有符号权重 `b,c`，存在无符号激活使 16 位二元和饱和，当且仅当 `abs(b+c)>128`。[静态扫描](../avx2/GUARD.md)发现 21,529,344 对中有 246,852 对具备此条件，涉及 42,242 个输出列中的 39,898 列。这是自由选择输入时的风险，不能等同于实际运行发生饱和的次数。缩小量化范围后权重落在 [−64,64] 内，风险对归零，但相对全范围 INT8 仍有 20 个决策变化。

只在最后两层分类头直接用 AVX2，其余投影拆分激活，1,742 个分数的字节发生变化，零次改判。只在编码器直接使用 AVX2 时出现 450 次改判。两种干预的效果不能简单相加。

## 批次是实验条件的一部分

[DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html)为整个输入张量选择一组尺度和零点，因此句子可能与同批的其他样本共享数值范围。每轮都恰好覆盖 872 条数据，比较前恢复原始 ID 顺序。

| 批次 | 重编码正确数 | 重编码相对原批次改判 | 直接 AVX2 相对同批重编码改判 |
|---|---:|---:|---:|
| 顺序每批 8 条 | 787 | 0 | 451 |
| 每批内部逆序 | 787 | 0 | 451 |
| NumPy 种子 42 打乱后重新分批 | 790 | 19 | 455 |
| 每批 1 条 | 789 | 16 | 456 |

四种批次下 FP32 的所有输出字节均相同。批内逆序也保留了四条路径上的全部输出字节。单独开启全部 ORT 图优化时，重编码模型改判 6 条，3 条变对、3 条变错，准确率不变。优化后的原始有符号模型与重编码模型在本机输出相同。这些是固定运行环境的观测，尚未确定首次出现浮点差异的具体算子。

同一份优化后 U8 图在两种 CPU 上还出现了另一种差异。[只改一个浮点数](THRESHOLD.zh-CN.md)，把 255 号的一个激活值改成相邻的 binary32 值，249 号就会改判。直接把精确有理数商舍入成整数会漏掉这个边界。

[只交换两条样本的批次](BATCH.zh-CN.md)，就会让未被改动的 527 号改变分类。只给 522 号的一对乘积引入一次饱和误差，也能让 527 号翻转。对照追踪了批次共享的尺度，并核验了实际点积和观测分类。

## Lean 证明的边界

1. [LinearRecode.checked](../../docs/Linear.md#audit-an-s8-to-u8-graph-rewrite)逐字节检查全部 38 个投影的 **43,058,688 个权重和 42,242 个零点**，证明任意合法输入下去零点整数乘积相同且宽位累加安全。图上其他字段和未改动的连接由独立的 Python 检查核对。
2. [Logits.lean](Logits.lean)从保存的两类 binary32 分数和标签开始，核验有限性、并列时取首项的 ArgMax、混淆矩阵、两组正确数、改判数、变对和变错数，以及报告为相同的完整输出。正零与负零并列。每行占一个 32 位数位，可并行核对全体验证样本。对 2³²−1 取模即可在无进位时求出指示量之和。[生成脚本](proof.py)为 `SST2.Capture.checked` 构造新的字面量。每个 [CSV](evidence/logits.csv) 数据格按负面、正面次序记录两个十六进制 binary32 字。

前一组证明止于整数归约，后一组始于存档输出。下载、解析、推理执行、图改写、指令派发记录、标签及分数来源，以及两者之间的浮点计算仍依赖实测。NumPy 误差统计在回放时重算。仓库不包含模型参数或样本原文。
