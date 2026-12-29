# 同一张 MiniLM 量化图移到另一条 CPU 路径，哪些决策会变？

[English](README.md) · [直接检查自己的模型](GUARD.md) · [29 组结果与全部变化 ID](minilm.json) · [Qwen 生成案例](../qwen/)

**答对数增加 4 条，但 54 个意图判断发生了变化。** 在 BANKING77 的 3,080 条真实测试请求中，15 条从对变错，19 条从错变对，另有 20 条从一种错误变成另一种错误。采用固定分类头和同一份模型，才能把这种变化定位到具体的整数实现。

原始 [MiniLM 有符号权重](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_qint8_avx512_vnni.onnx) 面向 VNNI。我们有意测试将它移到可能发生 16 位饱和的 AVX2 内核。这一风险在 [ONNX Runtime 文档](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#data-type-selection) 里有明确说明。结论依赖实际选择的内核和配对布局。

## 从一对字节到一次误判

第 1,585 号请求的真实意图是“取款被拒”。将首层查询投影 CLS 的第 100 列单独替换为饱和路径对应的整数，最终预测就变成“取款处理中”。输入 `[136,255]` 和权重 `[-35,-127]` 在 K 维的第 98、99 项相乘相加，−37,145 被截到 −32,768，零点补偿后的整列从 −23,894 变成 −19,517。

[单点试验](intervene.py) 沿精确路径寻找该样本未被掩码位置的每次潜在饱和，逐一替换并运行下游图，恒等替换必须保持隐藏状态的所有字节。398 次独立试验中有 17 次让这个请求改判。第 3 号请求也有 609 次试验，其中 197 次将错误的“送达时间预估”改成正确的“银行卡未到”。这两个例子选自已经观察到分类变化、分数接近的样本。

## 结果

| 在同一 CPU 上执行的路径 | 答对数 | 相对基准预测变化 | 隐藏输出逐字节一致 |
| --- | ---: | ---: | :---: |
| 原始 VNNI 与精确 U8 重编码 | 2,606 | 0 | 是 |
| oneDNN AVX2、独立 GCC AVX2 | 2,610 | 54 | 否 |
| 共用最优顺序，省略补偿 | 2,615 | 50 | 否 |
| 独立最优顺序，省略补偿 | 2,621 | 55 | 否 |
| 稀疏修正，含多种行顺序 | 2,606 | 0 | 是 |
| 两段激活或两张权重矩阵 | 2,606 | 0 | 是 |
| 发布者单独量化的 AVX2 模型 | 2,611 | 54 | 否 |
| 同一分类头加 FP32 编码器 | 2,618 | 45 | 否 |

只替换 36 个常量有符号权重投影，保留 12 个运行时右操作数的注意力乘法及浮点计算。先用 U8 重编码图为训练集 10,003 条请求提取均值池化、L2 归一化的向量，对每类取平均再归一化。全程固定这 77 个中心、原始行序、长度 64、批量 16，末批用最后一条补齐。训练集和测试集各有 30、5 条被截断。打分采用双精度和首个最大值。隐藏输出摘要覆盖含补齐行的 193 批。

同一台 EPYC 9654 上，三个标准 ONNX 修正经 ORT 全优化和 OpenVINO CPU 静态编译后，在各自后端内保持原图输出。两套编译基准各自相对关闭优化的基准改变 21 条预测。跨指令集还会发生单独的 [Softmax 浮点偏差](../mlas/)。更换编译器、处理器或动态量化分批时应重新验收。

## 复现

在仓库根目录运行。使用 x86-64 Linux、AVX2、支持 C++17 的 GCC 或 Clang、`objdump`、Python 3.13 和固定的 Lean 工具链。[下载清单](assets.json) 固定版本和文件摘要。缓存完整后可用 `--offline`。

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r examples/avx2/requirements.txt
export CACHE="$PWD/.work/avx2/cache" OUT="$PWD/.work/avx2/run"
python examples/avx2/test.py --simd --cache "$CACHE"
python examples/avx2/run.py all --cache "$CACHE" --output "$OUT" --matching --exact-head
python examples/avx2/intervene.py --cache "$CACHE" --output "$OUT"
python examples/avx2/report.py "$OUT" "$OUT/report.json"
```

`capture` 只提取输入和第一个投影，`prepare` 在此基础上编译并生成图。`evaluate` 先核对已记录的文件摘要，再复用受信任的工作目录。用以下命令替代上面的 `all`，再执行干预和报告命令即可复现 29 组对照。会生成 18 张图，须为依赖、图、状态和证明留出数 GiB 磁盘，其中 `--exact-head` 保存约 606 MB 隐藏状态。

```sh
python -m pip install --only-binary=:all: openvino==2026.5.1
JOBS=4 examples/onednn/build.sh
python examples/avx2/run.py all --cache "$CACHE" --output "$OUT" \
  --matching --exact-head --optimized --openvino --comparators \
  --onednn-prefix .work/onednn-3.15/install
```

## 从权重到分类决策

```sh
lake build
M="$CACHE/mini/onnx/model_qint8_avx512_vnni.onnx"
python scripts/linear.py onnx "$M" "$OUT/linear" --all --max-k 64 --bind-columns
python scripts/linear.py verify "$M" "$OUT/linear" --nanoda
python scripts/linear_recode.py "$M" "$OUT/recode.onnx" "$OUT/recode-proof" --nanoda
python examples/scores/replay.py "$OUT" --banking77 --exact-bytes --keep "$OUT/score-proof" > "$OUT/scores.json"
for key in recode raw; do
  .lake/build/bin/qpool "$OUT/$key.hidden.f32" "$OUT/mask.u8" \
    "$OUT/centers.f64" "$OUT/$key.pred.bin"
done
```

- [Linear](../../docs/Linear.md) 覆盖 48 个整数乘法点的加宽累加。重编码证书核对 36 个投影的 10,616,832 个权重和 20,736 个零点。`--nanoda` 使用独立内核复核。
- [Pair](../../Quantization/Pair/Repair.lean) 证明激活拆分、稀疏修正与分块归约。[匹配证书](../assignment/) 给出不同共享约束下的最小残差项数，从 85,238 降至 38,541（奇偶匹配）、35,487（共享无约束匹配）或 27,968（独立匹配）。最小残差项数并不保证最少改判或最低延迟。
- 编译出的 [qpool](../../Quantization/Pair/Head.lean) 对保存的隐藏状态、二值掩码和固定中心做二进制有理数计算，比较除以公共正范数前的点积。另一份[分数证书](../scores/) 核对两组共 474,320 个实测双精度分数、所有首个最大值和全部变化 ID。
- 证明边界之外包括 ONNX 解析、编译、浮点执行、类别中心的来源和数据集标注。[oneDNN 重放](../onednn/) 提供 JIT 指令证据。

在相邻 [lean-apache-arrow](https://github.com/shencebebetterme/lean-apache-arrow) 仓库使用其 Python 环境，按 ID 还原打乱的预测行序并检查跨行组比较。保留 `OUT` 的绝对路径。原始路径应返回 1，报告 54 处差异。修正路径应返回 0。

```sh
python scripts/keyed.py "$OUT/recode.parquet" --id sample_id --column prediction \
  --candidate "$OUT/raw.parquet" --certify "$OUT/arrow-raw"
python scripts/keyed.py "$OUT/recode.parquet" --id sample_id --column prediction \
  --candidate "$OUT/sparse.parquet" --certify "$OUT/arrow-sparse"
```

## 来源

[原始模型](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 和 [Xenova 对照导出](https://huggingface.co/Xenova/all-MiniLM-L6-v2) 标注 Apache-2.0。Xenova 的 36 张常量权重矩阵没有风险对。[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) 来自 [Casanueva 等](https://aclanthology.org/2020.nlp4convai-1.5/)，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。我们分词、截断、分批并导出分数与预测。仓库不包含原模型或语料。[ONNX Runtime 头文件](https://github.com/microsoft/onnxruntime/tree/v1.24.4) 来自 MIT 许可的固定标签。
