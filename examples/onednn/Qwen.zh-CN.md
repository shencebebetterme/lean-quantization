# 跟踪 Qwen2.5 中的一次 AVX2 输出写入

[English](Qwen.md) · [oneDNN 构建方法](README.zh-CN.md) · [寄存器与内存证据](evidence/qwen.json) · [336 条投影记录](evidence/qwen.projections.tsv) · [解码实验](../qwen/) · [布局折叠与计时](Deployment.zh-CN.md)

两个输入字节恰好等于零点。它们对中心化点积的贡献为零，但实际 AVX2 内核给结果多加了 **1,134**。硬件写监视点捕捉到这一块计算时，输出从 **6 变为 1,140**。本机默认 VNNI 路径返回 6。

## 实验条件

使用 ONNX Runtime CPU 1.24.4，关闭图优化，导出 [Qwen2.5-0.5B-Instruct INT8](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/blob/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/onnx/model_int8.onnx) 的全部 168 个常量权重 MatMulInteger 节点。[解码器](../qwen/decode.py) 按聊天模板编码 “What is the capital of France?”，26 个输入词元预填后选出词元 785。下一次调用使用这个词元和全部 48 个键值缓存张量，核对已有缓存没有变化，并选出词元 6,722。

对每个投影，先用独立 i64 点积核对 ORT 输出的每个 i32 值。然后在两个独立进程内，把相同的实测激活送给[同一 oneDNN 封装](kernel.hpp)，分别设置 AVX2 上限和使用原生调度。这样可单独观察局部算术差异。另有[干预实验](../qwen/isolate.py)追踪误差在完整生成过程中的影响。

| 阶段 | i32 输出 | 预测饱和次数 | AVX2 直接计算的差异数 | 受影响节点 | 最大绝对差 |
|---|---:|---:|---:|---:|---:|
| 预填 | 7,907,328 | 304 | 56 | 6 | 23,115 |
| 第一次解码 | 304,128 | 24 | 7 | 5 | 7,268 |

AVX2 饱和模型逐项匹配全部输出。VNNI 直接计算和两种修正都得到 **零差异**。一个结果可能受到多次饱和影响。仅第 21 层注意力输出投影在预填时就有 274 次饱和，最终变化的输出有 26 个。

168 个矩阵共含 357,826,560 个有符号权重，715 对相邻权重可能饱和。三列权重的 L1 范数乘 255 超过 2²⁴。使用正权重之和与负权重之和绝对值中的较大者能得到[紧的统一界](Accumulator.lean)。304,128 列中的最大值是 36,856，所以界为 **9,398,280**。Lean 证明这个界可以达到，且允许范围内的整数都有精确的 binary32 编码。这个界保证整数转浮点数时的精度，另需检查中间饱和。

## 第 25 行、第 62 列的写入

原图节点 630 为 `/model/layers.3/mlp/down_proj/MatMul_quant`，K 为 4,864，激活零点为 253。该矩阵只有一对可能饱和的权重。所有下标从 0 开始。

| 量 | AVX2 | VNNI |
|---|---:|---:|
| K = 2244..2247 的激活 | 253, 253, 253, 253 | 253, 253, 253, 253 |
| 第 62 列的权重 | −2, 4, −7, −127 | −2, 4, −7, −127 |
| 当前累加器的 K 起点 | 1,920 | 2,048 |
| 点积指令前的累加值 | 8,349 | 14,927 |
| 四个字节的贡献 | −32,262 | −33,396 |
| 点积指令后的累加值 | −23,913 | −18,469 |
| 全部通道的原始点积 | −60,339 | −61,473 |
| 减去 `253 × (−243)` 后 | 1,140 | 6 |

两个乘积对的和分别为 506 和 −33,902。VPMADDUBSW 在扣除零点补偿前把第二个和截到 −32,768。把权重 −127 改成 −121 后恰好满足安全判据。中心化后的残差为 `(253−253) × (−6) = 0`。

```asm
# AVX2，下标 6
vpmaddubsw ymm6,ymm3,ymm1
vpmaddwd   ymm6,ymm7,ymm6
vpaddd     ymm13,ymm13,ymm6
# 随后在偏移 0x14b6 处
vmovdqu    YMMWORD PTR [rbx+r11*1+0x20],ymm0

# VNNI，下标 14
vpdpbusd   zmm24,zmm0,zmm4
# 随后在偏移 0x1040 处
vmovups    ZMMWORD PTR [r14+0xec0],zmm24
```

这四个输入字节在许多行都会出现。为确定具体输出，[调试脚本](trace_jit.py) 在 `dnnl_memory_create_v2` 记录激活、权重、目标矩阵和零点地址。脚本核对完整激活与权重缓冲区，然后在单步点积结束后，监视目标矩阵偏移 `4 × (25 × 896 + 62) = 89,848` 字节的地址。第一次改变数值的写入必须由对应向量分量命中该地址。点积与写入的机器码都需匹配未调试时转储的内核。

- AVX2 在该地址已有数值 6，下一次改变数值的写入给出 1,140。
- VNNI 在该地址已有 K=2,048 时的原始累加值 −22,005。随后 K=3,072 和 4,096 时写入 −58,184、−40,727，最终补偿后得到 6。
- 调试器在原语返回时计算完整目标矩阵的哈希，并与独立运行的原始结果核对。

## 复现

先完成 [CPU 构建](README.zh-CN.md)。请使用能精确执行该模型、且默认调度到 VNNI 的基准主机。命令在仓库根目录执行。

```sh
python -m pip install --only-binary=:all: -r requirements-model.txt \
  onnxruntime==1.24.4 pyarrow==23.0.1 tokenizers==0.22.2
python examples/onednn/check.py --qwen .work/qwen-cache --isa avx2 native \
  --lean --report .work/qwen.json --artifacts .work/qwen-jit
lake --wfail build Quantization.Pair.Head Quantization.Pair.Scalar
lake env lean -DwarningAsError=true examples/onednn/Accumulator.lean
```

[清单](../avx2/assets.json)固定了约 520 MB 的公开下载。加 `--offline` 可限定为只用已有缓存。报告附带同名的 `.projections.tsv`，包含逐节点统计和输入、输出摘要。请为可选的 JIT 产物指定新目录，并将生成的文件留在本地。生成的 Lean 文件中包含模型数据。

- 省略 `--lean` 时执行数值和反汇编检查。若只需三组指令轨迹和写监视点，可传 `--trace`。轨迹检查需要 Linux x86-64、支持 Python 与 ctypes 的 GDB、调试子进程的权限和匹配的内核布局。本机按 CPUID 返回的 XSAVE 偏移读取 ZMM 高位。
- 使用 `--lean` 时，[生成器](qwen_proof.py)核验完整的 896、4,864、896 字节点积，记录的指令字节、寄存器变化和监视到的写入。九个定理导出后由 Nanoda 复核。前两处为预填的注意力输出和降维投影，第三处为第一次解码的查询投影，37,200 在这里被截为 32,767。两个阶段最早出现变化的投影都在其中。
- 证明从捕获的字面值开始。缓冲区身份、指令解码、模型来源和物理执行由主机程序实测。[合成边探针](evidence/layout.json)另外覆盖 M ∈ {1, 26, 29, 64, 128}、K ∈ {896, 4864} 和 N ∈ {128, 896, 4864} 的全部 30 种组合。

## 用重排后的上游投影运行完整解码器

[部署脚本](deploy.py)把最宽的 24 个激活 Gather 折入前面 SwiGLU 分支的门控和升维权重。两种 oneDNN 调度下，显式排列与折入权重这两种修正都在 128 条提示和全部 1,760 次贪心选择上匹配原模型。[报告](evidence/deployment.json)包含行列检查、中间张量哈希、执行计数和配对计时。

```sh
python examples/onednn/deploy.py --cache .work/qwen-cache --output .work/dnnl-quick \
  --lean --isa avx2 native --prompts 1 --pairs 4
```
