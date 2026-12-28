# 为什么中心化后的全零行会改变一道 ARC 题的答案？

[English](Solo.md) · [MLAS 实验](../mlas/DIRECT.zh-CN.md) · [Qwen2.5 部署](Deployment.zh-CN.md) · [oneDNN 记录](evidence/solo.json) · [Lean 定理](ChoiceScope.lean)

在 [Qwen2.5-0.5B-Instruct INT8](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct/blob/22942cb7d7ba4cc81bb4673549ca4d4614469b5e/onnx/model_int8.onnx) 第 3 层下投影中，一整行的 **4,864 个激活字节**都等于激活零点。中心化后每个乘积都是零。保留原权重顺序并限制为 AVX2 时，oneDNN 实际输出的这一行却有 895 个零和第 62 列的一个 1,000。只把这个整数改成 0，Mercury_7212993 就从 B 改答正确的 C。单独改第 12 行或单独改第 37 行都有效，全词表第一名也均从词元 425 变成 356。

[QEMU Haswell 上的 MLAS 实验](../mlas/DIRECT.zh-CN.md) 还发现 Mercury_7250058 会从 A 改答 B。宿主机的 oneDNN 原本就选 B，修正后仍选 B。两种系统的局部整数张量可以完全相同，最终分数仍有差异。现有证据不足以将这种差别归因于某个特定浮点算子。

| 32 题子集中的序号和题号 | 标准答案 | 词元行 | MLAS 客体 | oneDNN AVX2 | 局部交换 | 全图重排 | 原生 VNNI 反向切换 |
|---|---|---:|---|---|---|---|---|
| 3 · Mercury_407327 | D | 78 | A → D | A → D | A | D | D → A |
| 10 · Mercury_7250058 | B | 44 | A → B | B → B | C | D | D → C |
| 14 · Mercury_7212993 | C | 12 | B → C | B → C | C | D | D → D |
| 14 · Mercury_7212993 | C | 37 | B → C | B → C | C | D | D → D |
| 21 · CSZ20679 | C | 34 | A → A | A → C | A | B | B → A |
| 24 · MCAS_2001_5_19 | C | 8 | B → A | B → A | B | B | B → D |

行列和样本均从零编号。子集取 [ARC 两个测试集](../mlas/ARC.zh-CN.md)各自的前 16 道题，先 Challenge 后 Easy。选出的五道题及具体位置用于分析机制。“局部交换”和“全图重排”是另外两次 AVX2 运行，均未手工修改整数输出。投影计算精确不保证模型能答对题目。

## 非零值是从哪里来的？

第 62 列在通道 2246、2247 的权重为 −7 和 −127。这是 4,864 × 896 权重矩阵中唯一不安全的相邻对。设激活零点为 `z`，未经中心化的乘积和为 `−134z`。先饱和至 −32,768 再做零点补偿，最终点积就是 `max(0, 134z − 32768)`。[Lean 证明](ChoiceScope.lean)允许前后接任意数量的安全权重对，并给出非零误差出现的精确阈值 **245**。零点为 252 和 253 时误差分别是 1,000 和 1,134。另一个[法国首都提示的 JIT 写入监视案例](Qwen.zh-CN.md)追踪了同一对权重。

* [构图程序](solo.py) 逐字节重建 MLAS 的诊断图，仅将 168 个整数投影的注册改为 [oneDNN 内核](kernel.hpp)。其余计算由 ONNX Runtime 1.24.4 CPU、四线程、关闭图优化执行。这里主动接入了自定义算子。目标投影后的标准 Add 接受仅一项非零的 int32 修正张量。
* [运行程序](solo_capture.py) 对每种指令集分别完整检查目标投影的 235,648 个整数输出。五道题共 42 个中心化后全零的行。逐行检查两条路径的输入字节、零点相同，两个实际输出行仅一个位置有差异。正向切换时该列改为原生值，反向则把 AVX2 实测值放入原生路径。其他行和后续计算可以不同。所有实验还按逆序复测，未修改的基线与各自独立模型的完整末位分数逐位一致。
* 两条路径分别执行 **18,312** 次 oneDNN 3.15 矩阵乘。受控 AVX2 路径使用 `gemm:jit`，未设指令集上限时使用 `brg_matmul:avx512_core_vnni`。局部交换只把该投影的通道 2247 与 2248 对调。Lean 的 `qorder` 检查器将整个矩阵与实际 Gather 对照，并验证最少需移动两个通道。全图重排使用[原有部署方案](Deployment.zh-CN.md)，它在 AVX2 上的结果与原生三种布局、独立的 ORT 无符号重编码在所有题目的全部 151,936 个末位分数上完全一致。
* 五个 AVX2 激活张量、原整数输出及各单点修正结果恰好逐字节重建 [MLAS 客体归档](../mlas/direct/) 中的 **11,769,600 字节**。47 次 AVX2 运行的全词表摘要、选项分数和第一名都与独立宿主机 `PairRaw` 记录一致。其中 8 次选择题答案与客体不同。42 个单点切换分别使 AVX2 上的 23 次和 VNNI 上的 26 次作答改变。第 14 题中，同样把 1,000 改为零，选第 26 行得到 A，第 33 行得到 D，第 12 行得到 C。[位置定理](ChoiceScope.lean)证明如果后续计算对这些位置的交换保持不变，就不可能出现这种差异。

## 复现

从仓库根目录运行。第一条命令只需 Python 标准库和已提交的 [6,708 字节结果表](evidence/solo.bin)，第二条还需指定的 Lean 工具链、leanexport 和 Nanoda。

```sh
python3 -S examples/onednn/solo_replay.py
python3 -S examples/onednn/paired_proof.py solo --lean
```

[成对证明](evidence/solo-proof.json)按先 AVX2 后 VNNI 的顺序核验 84 组切换前后答案。导出项读取器先用紧凑记录逐字节核对输入及所有改答位置，再交给 Nanoda 复核。所有四选一决策共同的最大安全扰动半径为 0.0000743865966796875，作用对象是**各选项分数**，允许各自独立变化。全词表第一名在采集阶段从完整输出核验。通用证明格式的 `recode` 和 `raw` 在这里分别表示基线与单点切换。

在真实 CPU 上运行时先按[部署文档](Deployment.zh-CN.md)准备 `.work/dnnl-deploy/kernel.so`，再准备 [ARC 缓存](../arc/README.zh-CN.md)，使用新输出目录。该复现需要支持 AVX-512 VNNI 的宿主机及[指定的 oneDNN 构建](README.zh-CN.md)。

```sh
python examples/onednn/solo.py --cache .work/qwen-cache --graphs .work/dnnl-deploy \
  --output .work/qwen-solo
python3 -S examples/onednn/solo_replay.py --directory .work/qwen-solo
```

完整运行会从两组各 4,864 项的点积生成 Lean 证明，核验全部选择题答案和全词表第一名，并将导出的证明交给 Nanoda 独立复核。运行时执行和采集字节的来源属于实验证据。结果适用 [ARC 署名和许可](../arc/README.md#attribution-and-scope)。
