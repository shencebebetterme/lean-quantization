# 在原版 ONNX Runtime CPU 执行提供程序上运行 MiniLM

[English](README.md)

同一个[有符号 INT8 MiniLM 模型](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx)分别在 AMD EPYC 9654 和
[QEMU Linux 用户态模拟器](https://www.qemu.org/docs/master/user/main.html)的 Haswell-v2 虚拟 CPU 上运行。两者均使用未改动的 ORT 1.24.4 Linux x86-64 wheel。
发布者为该模型指定了 AVX-512 VNNI。把它部署在只有 AVX2 和 FMA 的环境中，会暴露
[ORT 文档描述的饱和问题](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection)。
QEMU 动态翻译 wheel 内的 MLAS 代码。本实验验证这组输入上的数值行为，无法据此推断物理 Haswell 机器上的性能。

## 复现

从仓库根目录执行。需要 Linux x86-64、Bash、GCC/G++、binutils、XZ、curl、CPython 3.13 和仓库固定的 Lean 工具链。
参照机支持 AVX-512 VNNI，无 AMX。其他机器可为 `verify.py` 加上 `--guest-only`，单独的跨 CPU 见证需要两种执行路径。

```bash
set -euo pipefail
T=$(mktemp -d)
python3.13 -m venv "$T/venv"
PY=$T/venv/bin/python
"$PY" -m pip install numpy==2.1.3 onnx==1.20.1 onnxruntime==1.24.4 pyarrow==27.0.0 tokenizers==0.22.2
CACHE=$T/cache
OUT=$T/prepared
"$PY" examples/avx2/run.py prepare --cache "$CACHE" --output "$OUT"
```

可使用现成的 `qemu-x86_64`，或从 [Debian 存档](https://snapshot.debian.org/package/qemu/1%3A10.0.13%2Bds-0%2Bdeb13u1/)解压本次使用的静态程序。
下面的命令只在私有目录中解压文件，无需安装系统软件包。

```bash
curl -fsSL -o "$T/qemu.deb" https://snapshot.debian.org/file/dec1373851d29f91642c197f4a339d0d2ad25ed0
echo "ca6ede739327a20ae5a3498230c8a3a9a072c586e131bc6bcc1201eb1725e336  $T/qemu.deb" | sha256sum -c -
ar p "$T/qemu.deb" data.tar.xz | tar -C "$T" -xJf - ./usr/bin/qemu-x86_64
QEMU=$T/usr/bin/qemu-x86_64
"$PY" examples/mlas/test_audit.py
"$PY" examples/mlas/verify.py --cache "$CACHE" --output "$OUT" --qemu "$QEMU" --audit --custom
```

去掉 `--custom` 可只运行标准 ONNX 图。启用该选项会另行加载本地编译的 [AVX2 算子](../avx2/kernel.cc)作对照。
去掉 `--audit` 可只快速核对最终隐藏状态。若只需在虚拟 CPU 上运行原始图，可执行下面的命令。

```bash
"$QEMU" -cpu Haswell-v2 "$PY" examples/mlas/replay.py "$CACHE/mini/onnx/model_qint8_avx512_vnni.onnx" "$OUT/ids.npz" "$T/guest.bin"
```

运行器检查 ORT 构建版本 `2d924974ef`，仅启用 CPU 提供程序，禁用图优化 `ORT_DISABLE_ALL`，算子内使用 3 个线程，算子间使用 1 个线程，关闭算子内自旋。
[资源清单](../avx2/assets.json)固定 MiniLM 和 [BANKING77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6) 的版本。
[verify.py](verify.py) 核对每张图的 SHA-256，并对按键名排序后连接的小端 int64 输入数组核对摘要。

## 第一批数据的差异

测试集前 16 条补齐或截断到 64 个词元。表内摘要覆盖 `last_hidden_state` 按 C 顺序排列的全部 `16 × 64 × 384` 个 float32 值。

| 执行路径 | SHA-256 前缀 |
|---|---|
| 原生原图，以及原生与虚拟 CPU 的 `split`、`sparse` | `566bb55b0c056f77` |
| 虚拟 CPU 原图，以及原生与虚拟 CPU 的 `raw` | `d1378e5ddeba4852` |
| 虚拟 CPU 上运行的三种标准修正 `recode`、`halves`、`residual` | `566bb55b0c056f77` |

[MLAS 分派代码](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/platform.cpp#L381-L512)读取 CPUID 和 XCR0。[cpu.c](cpu.c) 使用相同的启动方式复核这些位。
虚拟 CPU 的 XCR0 为 `0x7`，无 AVX-512、VNNI 或 AMX。对标准图，`--audit` 在 QEMU 的 `-d in_asm` 翻译日志和 wheel 里查找连续的指令字节，
分别对应 [U8×S8](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S#L72-L82)
与 [U8×U8](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/x86_64/QgemmU8X8KernelAvx2.S#L376-L385) GEMM 内循环。
前者包含 `vpmaddubsw → vpmaddwd → vpaddd`，经 `recode` 后该片段消失。翻译日志显示哪些指令块被编译，不能证明指令的动态执行次数或逐条语义。

加上 `--exec-trace` 还会对原图和重编码图核对执行日志中的指令块入口地址。脚本通过管道和 GNU grep 过滤数 GiB 的事件，需多花几分钟。连接后的指令块可能不产生新的入口事件，因此每种预期片段只要求观测到匹配的入口。

[audit.py](audit.py) 另建仅增加输出的诊断副本，检查最终张量保持不变，再独立复算原图 48 个 [MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html) 的
**28,311,552 个 int32 单元**。先按零点中心化求积。对于虚拟 CPU 上的 36 个 U8×S8 投影，再针对每对相邻的**未减零点**的乘积和 `p` 加入修正量 `clip(p, -32768, 32767) − p`。
用 [Lean 已证明的安全配对判据](../../Quantization/Pair/Scalar.lean)跳过不可能饱和的项。其余 12 个动态 U8×U8 注意力矩阵乘直接使用宽整数求积。

| 激活轨迹 | 饱和对数 | 其中未掩码 | 净修正量非零的单元数 | 其中未掩码 |
|---|---:|---:|---:|---:|
| 虚拟 CPU 实际轨迹 | 30,413 | 8,124 | 30,410 | 8,121 |
| 对原生 VNNI 激活假设发生饱和 | 36,949 | 9,433 | 36,920 | 9,409 |

在首层 query 投影 `[0,0,17]`，第 98、99 项给出 `136 × (−26) + 255 × (−127) = −35,921`。
饱和到 −32,768 后多出 3,153。激活零点为 136，全列输出从 −16,966 变为 −13,813。前面各层的结果会影响后续激活，所以上表两行计数不同。

对每种标准修正，脚本逐个检查实际发出的 48 或 84 个 MatMulInteger，以原始权重复算 36 个合并后的投影，并比对原图 144 个动态输入输出张量的联合摘要。
这些实测只覆盖给定输入。[Lean 结果](../../Quantization/Pair)证明算术约定，导入、图执行、汇编、模拟和张量提取仍依赖实验核对。

## 另一种浮点差异

跨 CPU 的首批吻合不能推广到所有批次。在 VNNI 主机上，用同一张 `recode` 图复跑测试集第 544–559 行。

```bash
lake --wfail build Quantization.Linear.Bounds Quantization.Rounding
lake env lean -DwarningAsError=true examples/mlas/Softmax.lean
"$PY" examples/mlas/drift.py --output "$OUT" --qemu "$QEMU"
```

[drift.py](drift.py) 检查第 0–4 层 Softmax 的输入及对应的量化尺度、零点均逐位相同，概率值却有差异。
第 4 层只有一个量化编码不同，位于测试样本 545、注意力头 10、查询位置 14、键位置 12，索引均从 0 开始且未被掩码。
对相同尺度 `0x3b7f5fa1`，相邻的 binary32 值 `0x3d378cbb` 与 `0x3d378cbc` 分别得到编码 11 和 12。后续 U8×U8 的第 0 列点积分别为 1,492 和 1,516。全部 32 列均发生变化。右侧输入矩阵及其零点 132 在两次运行中逐位相同。

[Softmax.lean](Softmax.lean) 从采集到的位模式出发，检查精确比值取最近偶数，以及先将商正确舍入到 binary32 再取最近偶数的结果。
它证明两组 64 项点积在任意分块和排列下均得到上述结果，且所有 int32 部分和安全。
`row_effect` 证明，对于键位置 12 的 32 个值 `b`，无论其余 63 对相同的 U8 输入取何值，两侧独立分块后，原生结果减去虚拟 CPU 结果都等于 `b − 132 ≠ 0`。
Python 复跑会将两组 64 项点积和全部 32 列差值与 Lean 导出值逐一比对。证明以实测 Softmax 输出为前提，未形式化浮点 Softmax 实现。

独立内核复查可执行 `python3 examples/mlas/check_proof.py`，需能在 `lake env` 下调用 `leanchecker`、`leanexport` 和 `nanoda_bin`。脚本核对 `threshold`、`captured_exact` 和 `row_effect` 的导出记录并重放依赖证明，无需加载模型。
