# 从 MiniLM 点积追到 oneDNN 的 JIT 指令

[English](README.md) · [MiniLM 实测](evidence/minilm.json) · [字节穷举结果](evidence/domain.json) · [分块边界](evidence/layout.json) · [Qwen 写监视点](Qwen.zh-CN.md) · [部署 Qwen](Deployment.zh-CN.md) · [Qwen 注意力](Optimizer.zh-CN.md) · [完整模型实验](../avx2/) · [Qwen3](Qwen3.zh-CN.md) · [单点切换](Switch.zh-CN.md) · [离线实验](index.html) · [全零行干预](Solo.zh-CN.md)

MiniLM 第一层查询投影中，首个 CLS 位置第 17 列的精确值是 **−16,966**。将 oneDNN 的指令集上限设为 AVX2 后，结果变成 **−13,813**。在调试器中单步执行可以看到，全部 3,153 的差值都来自一次有符号 16 位中间饱和。两种修正都恢复了原值。

我们把[面向 VNNI 发布的模型](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx)放到同一台 AMD EPYC 9654 上，主动切换两种调度设置，观察移植时的数值风险。[oneDNN 文档](https://github.com/uxlfoundation/oneDNN/blob/v3.15/doc/advanced_topics/int8_computations.md)明确说明了这种饱和风险，要求调用者选择兼容的量化范围。本机的默认 oneDNN 路径使用 VNNI。

## 36 个真实投影的结果

取 [BANKING77 测试集](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6)前 16 条，序列长度统一为 64。关闭图优化，在 ONNX Runtime CPU 1.24.4 中导出全部 36 个常量权重 MatMulInteger 的激活、零点和 i32 输出。另 12 个动态乘法不参与这项实验。独立 i64 点积逐项检查了基准输出。

| oneDNN 3.15.0 路径 | 实际实现 | 直接计算有差异 | 稀疏修正后 | 激活拆分后 |
|---|---|---:|---:|---:|
| 上限 AVX2 | `gemm:jit` | 36,920 | 0 | 0 |
| 不设上限 | `brg_matmul:avx512_core_vnni` | 0 | 0 | 0 |

- 每条路径检查了 **21,233,664** 个输出。AVX2 在 36 个投影中有 24 个出现差异，最大绝对差为 15,854。
- 按注意力掩码去掉填充位置、保留特殊 token 后，**4,396,032 个输出中有 9,409 个不同**。
- 在 10,616,832 个权重字节中，有 **85,238** 对相邻权重的和的绝对值超过 128。这些通道对遇到某些 U8 激活时可能饱和。稀疏修正为每对改动一个字节。
- 相邻通道对的饱和模型预测了 **36,949** 次中间饱和，并精确匹配每一个 AVX2 输出。一个点积可能包含多次饱和，因此饱和次数与变化的 i32 输出个数分开统计。

各投影在两条路径上使用相同的实测输入。要检查误差在完整模型中的传播和分类结果，可用[图内的 ONNX Runtime 插件](../avx2/kernel.cc)，它与本实验共用[同一份 oneDNN 封装](kernel.hpp)。

## 第 17 列的差值是怎样产生的

K 轴下标 96–99 的激活为 `[134, 132, 136, 255]`，对应权重为 `[−31, 17, −26, −127]`。两对乘积之和分别为 −1,910 和 −35,921。第二对低于下界 −32,768。

| 阶段 | AVX2 | VNNI |
|---|---:|---:|
| 处理这四个字节前的累加器 | 17,582 | 17,582 |
| 这四个字节的贡献 | −34,678 | −37,831 |
| 处理后的累加器 | −17,096 | −20,249 |
| 全部 384 通道的原始点积 | −49,173 | −52,326 |
| 减去 `136 × (−260)` 后 | −13,813 | −16,966 |

`--trace` 在 GDB 中重新执行第一个投影。脚本把整个 JIT 内核的 SHA-256 与[未调试运行时的转储](https://github.com/uxlfoundation/oneDNN/blob/v3.15/doc/performance/inspecting_jit.md)匹配，再检查向量寄存器中下标为 1 的 32 位分量所含的操作数字节，单步执行点积指令，最后重查全部输出矩阵。这一批中有 16 个相同的 CLS 行，因此轨迹按操作数和前缀累加值匹配，同一组值可能在多处出现。

```asm
# AVX2 转储 15，偏移 0x6b6
vpmaddubsw ymm6,ymm3,ymm0     # -1910, -32768
vpmaddwd   ymm6,ymm7,ymm6     # -34678
vpaddd     ymm8,ymm8,ymm6     # -17096

# VNNI 转储 0，偏移 0x30c
vpdpbusd   zmm14,zmm0,zmm6    # -20249
```

普通检查核对实际执行日志、行优先布局、运行时激活零点和生成的乘加指令。每个 `dispatch` 条目都保留了相应矩阵形状的 oneDNN 执行记录，只去掉了运行时间。JIT 可能生成未执行的多个候选内核。[调试器检查](trace_jit.py)还要求在第一次原始权重乘法中命中匹配的指令。

## 本地复现

需要支持 AVX2 的 Linux x86-64 主机、C++17 编译器、CMake、Make、GNU binutils、curl、tar、sha256sum 和 Python。实测版本为 GCC 11.5、CMake 3.26.5、binutils 2.35.2 和 CPython 3.13。以下命令在仓库根目录执行。

```sh
python3 -m venv .work/dnnl-env
source .work/dnnl-env/bin/activate
python -m pip install --only-binary=:all: numpy==2.1.3
python examples/onednn/test.py
JOBS=4 examples/onednn/build.sh
python examples/onednn/check.py
LF_DNNL_RUNNER=.work/onednn-3.15/matmul python examples/onednn/test.py
```

[构建脚本](build.sh)检查 [v3.15](https://github.com/uxlfoundation/oneDNN/releases/tag/v3.15) 源码包的 SHA-256，编译 CPU 单线程推理版本，安装到 `.work/onednn-3.15/`。若传入其他构建目录，请同时使用 `--runner DIR/matmul`。默认小例子无需模型，检查 256 个输出，其中 AVX2 有 11 处差异，覆盖正负向饱和及临界安全权重。

第一次[测试](test.py)只依赖 NumPy，会独立计算全域计数，核对存档的寄存器读数及报告总数，并用边界样例检查整数参考实现。设置 `LF_DNNL_RUNNER` 后还会测试真实 CPU 后端，并验证它能拒绝格式错误的二进制输入。

各指令集使用独立进程。默认只运行 `--isa avx2`。主机默认使用 VNNI 矩阵乘法时可传入 `--isa avx2 native`。在 AMX 主机上可用 `--isa avx2 vnni` 设置 [AVX512_CORE_VNNI 上限](https://github.com/uxlfoundation/oneDNN/blob/v3.15/doc/performance/dispatcher_control.md)。两种 VNNI 设置都要求实际实现名称包含 `vnni`，且 JIT 转储中出现 VPDPBUSD 指令。

### 在分块边界重新配对

K=258 时，AVX2 内核把归约维切成两个 129 字节的块。下标 129、130 在第二块内组成一对，按全局配对则分属两对。若仅这两项权重为 127、其余全零，全局修正就会同时漏掉这两个字节。取激活 255、零点 136，精确结果是 30,226，未经保护的计算得到 −1,777。

根据 [oneDNN 的分块参数](https://github.com/uxlfoundation/oneDNN/blob/v3.15/src/cpu/x64/gemm/gemm_info.cpp#L247-L255)和[块宽选择逻辑](https://github.com/uxlfoundation/oneDNN/blob/v3.15/src/cpu/x64/gemm/gemm_driver.cpp#L189-L212)，在本实验的单线程行优先 AVX2 路径中，K ≤ 256 时只有一块，位于 256 和 768 之间的偶数 K 拆成两等份，更大的 K 每块最多 384 字节。[Blocking.lean](Blocking.lean) 证明对正偶数 K，全局配对与内核一致的充要条件是 **K ≤ 256、K ≥ 768 或 K 能被 4 整除**。它还证明对任意分块，块内从头配对并保留末尾孤立项，即可恢复精确点积。

```sh
python examples/onednn/check.py --layout --isa avx2 native --report .work/layout.json
lake --wfail build Quantization.Pair.Scalar
lake env lean -DwarningAsError=true examples/onednn/Blocking.lean
```

探针为每一列设置两个相同的极值权重，逐一移过所有相邻位置。[实测配对起点区间](evidence/layout.json) 含两端，步长为二。K=258 的起点区间为 0..126 和 129..255。全局修正会漏掉 **128 个饱和输出中的 64 个**。14 种边界形状共漏掉 575 个，按块修正后全部恢复。探针还在 3 种 MiniLM 形状和 30 种取自 Qwen 维度的形状上测试了合成输入。这 33 种形状上，两种配对计划均完全正确。

### CPU 穷举

```sh
python examples/onednn/check.py --domain --isa avx2 native --report .work/domain.json
```

固定 K=2、激活零点 136，每批处理 128 行，将 65,536 个 U8 字节对与 65,536 个 S8 字节对全部交叉，共 **4,294,967,296** 种组合。每种组合都检查原始和稀疏修正后的 oneDNN 结果。AVX2 直接计算有 **153,563,371** 处差异，其中 78,847,501 次低于下界，74,715,870 次高于上界。VNNI 直接计算和两条稀疏修正路径全部匹配精确点积。另有[独立计数](reference.py)固定其中三个字节，解出第二个激活开始饱和的最小值。上述数字对应固定零点下的均匀全域。

### 采集第一批输入

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt \
  onnxruntime==1.24.4 pyarrow==23.0.1 tokenizers==0.22.2
cache=.work/minilm-cache
out=.work/minilm-capture
python examples/avx2/run.py capture --cache "$cache" --output "$out"
```

[输入清单](../avx2/assets.json)固定了模型、分词器和数据集的公开版本。采集结果包括 1,024 行的查询投影 `sample.npz` 和模型输入 `ids.npz`。

### 无需 oneDNN 和 GDB，直接复核现有证书

```sh
python examples/onednn/certificate.py --input "$out/sample.npz"
```

有了样本、NumPy 和仓库固定的 Elan 工具链，没有 AVX-512 也能复核已发布的七个定理。脚本检查输入和参考值摘要，用整数模型重建两条路径共十行观测结果，再填入存档的寄存器轨迹。只有整个 Lean 源文件的 SHA-256 与现场实测生成的文件完全一致，才会调用 Lean 和 Nanoda。这个步骤复核已存档的证书，不产生新的硬件测量。

### 实测两条 JIT 路径并生成新证书

```sh
model="$cache/mini/onnx/model_qint8_avx512_vnni.onnx"
python examples/onednn/check.py --input "$out/sample.npz" --isa avx2 native
python examples/onednn/check.py --model "$model" --input "$out/ids.npz" \
  --isa avx2 native --lean --report .work/minilm-jit.json --artifacts .work/jit-dumps
```

请为运行产物指定新的目录。它会保存每次执行的详细日志和 JIT 转储。加上 `--lean` 后还会保存 `Capture.lean`，其中包含首个激活行和查询投影权重，请将这些生成数据保存在本地。

- 模型模式要求本机 ONNX Runtime CPU 对该模型的计算结果与 i64 参考实现一致，出现差异时立即停止。如果主机只支持 AVX2，可以运行默认小例子，或传入在基准主机上采集的投影并设置 `--isa avx2`。
- 省略 `--lean` 时只做数值检查和反汇编。仅需寄存器轨迹时可用 `--trace`。两种轨迹模式都需要支持 Python 的 GDB、调试子进程的权限及这里对应的输入和内核布局。实测使用 GDB 10.2。布局变化可能导致无法匹配。
- `--lean` 自动启用轨迹检查，需要 Elan 和仓库固定的 Lean 工具链。[生成器](certificate.py)按 K 顺序打包 384 个激活字节和 384 列权重，检查 384 个基准输出及每种指令集上的五组观测。[Replay.lean](Replay.lean)基于[通道对定理](../../Quantization/Pair/Scalar.lean)证明补偿和两种修正。Lean 核验首个 CLS 行有 **20/384** 个直接输出改变，并绑定第 17 列的指令记录。Nanoda 独立复核导出的证明。整个检查需要数分钟。
- 证明从记录下来的字面值开始。它检查指令字节是否与两段固定序列一致，以及寄存器数值变化是否匹配整数公式。调试器读数、寄存器选择、x86 解码、模型解析和硬件执行属于实测环节。

## 传入自己的投影

单独使用 `--input case.npz` 可测试其他投影。以下小例子有非零激活零点，中心化后的乘积在 i32 范围内。

```python
import numpy as np

a = np.full((8, 64), 255, np.uint8)
b = np.zeros((64, 32), np.int8)
b[:2] = 127
np.savez("case.npz", a=a, b=b, a_zero=np.uint8(136), b_zero=np.int8(0),
         expected=(a.astype(np.int32) - 136) @ b.astype(np.int32))
```

执行 `python examples/onednn/check.py --input case.npz`。预期 AVX2 的 256 个直接输出全部出现差异，两种修正都将恢复精确值。

`a` 为至少二维的 U8 `[...,K]`，前导维展平为 M。`b` 为 S8 `[K,N]`，`a_zero` 是 U8 标量，`b_zero` 是全零的 S8 标量或 `[N]`。可选 `expected` 为 i32 `[...,N]`。要求维度均为正，K 为偶数，每个传入矩阵最多含 2²⁴ 个元素。对每一列，设 P 为正权重之和、N₋ 为负权重之和的绝对值，要求 `255 × max(P,N₋) ≤ 2²⁴`。[Accumulator.lean](Accumulator.lean) 证明这个界对全体 U8 激活和共享 U8 零点是紧的，并为范围内每一个整数构造了精确的有限 binary32 编码。

对每个块内配对的权重 `(b,c)`，[修正代码](matmul.cpp)计算 `e = b+c − clip(b+c, −128, 128)`，向 oneDNN 传入 `(b,c−e)`，再以 i32 累加 `(a_second−z) × e`。首个投影共有 1,699 处改动。第 17 列有四个残差项，共给主项 −13,981 加上 −2,985。另一种修正把激活和零点分别拆成低七位与最高位，权重不变，两次乘法的结果按 `low + 128 × high` 合并。
