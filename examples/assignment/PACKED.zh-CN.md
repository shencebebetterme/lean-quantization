# Lean 内核与 Nanoda 复核完整权重矩阵

[English](PACKED.md) · [移动量问题与模型版本](ORDER.zh-CN.md)

[packed.py](packed.py) 直接用 ONNX 中一组 MatMulInteger 投影的**全部有符号字节**，
证明最少移动量或证明无解。同一激活组内，所有共享激活、零点与 K 的投影使用同一排列。
证明覆盖 K 上的任意排列、任意 U8 激活行和任意 U8 激活零点。

四个模型导出的 256 个激活组已全部独立重放。读取器从定理中恢复了 436 个投影的
**819,462,144 个有符号字节**，覆盖全部输出列。可行的 232 个组中有 13 个必须
比基础下界多移动若干项。

| 模型 | 组数 | 投影数 | 权重字节数 | 基础下界 | 证明结论 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 96 | 168 | 357,826,560 | 658 | 最少移动 665 项 |
| Qwen3-0.6B | 112 | 196 | 440,401,920 | 1,900 | 最少移动 1,909 项 |
| all-MiniLM-L6-v2 VNNI | 24 | 36 | 10,616,832 | — | 各组均无解 |
| Xenova MiniLM | 24 | 36 | 10,616,832 | 0 | 全部可用恒等表 |

合计值是各组独立最少移动量之和。允许不同组自由共享重排表时，
须另解[全局分配问题](ORDER.zh-CN.md)。

| 模型 | 激活组首个 ONNX 节点 | 每组 K × N | 每组基础下界 → 最优值 |
|---|---|---|---|
| Qwen2.5 | 343、736、867 | 896 × 896 | 2 → 3 |
| Qwen2.5 | 1260 | 896 × 896 | 8 → 9 |
| Qwen2.5 | 1285、3250 | 4864 × 896 | 2 → 3 |
| Qwen2.5 | 2583（与 2587 共享） | 896 × 9728 | 2 → 3 |
| Qwen3 | 97（与 101 共享） | 1024 × 6144 | 2 → 3 |
| Qwen3 | 155、431 | 3072 × 1024 | 4 → 6 |
| Qwen3 | 413 | 2048 × 1024 | 2 → 3 |
| Qwen3 | 689 | 2048 × 1024 | 4 → 5 |
| Qwen3 | 1103 | 2048 × 1024 | 4 → 6 |

## 复现

在仓库根目录运行。按[项目说明](../../README.md)安装 Lean、lean4export 和 Nanoda。
[模型版本](ORDER.zh-CN.md#独立复核)应与证书中的摘要一致。Python 端重放仅需要 ONNX 和 NumPy。

```sh
python3 -m pip install -r requirements-model.txt
A=examples/assignment
Q=/path/to/qwen05/onnx/model_int8.onnx
Q3=/path/to/Qwen3-0.6B-ONNX/onnx/model_int8.onnx
M=/path/to/mini/onnx/model_qint8_avx512_vnni.onnx
python3 "$A/check_packed.py" -v
python3 "$A/packed.py" "$Q" "$A/orders/qwen-activation.json" --anchors 1260
python3 "$A/packed.py" "$Q" "$A/orders/qwen-activation.json"
python3 "$A/packed.py" "$Q3" "$A/orders/qwen3-activation.json"
python3 "$A/packed.py" "$M" "$A/orders/mini-activation.json"
R=/path/to/minilm/onnx/model_int8.onnx
python3 "$A/packed.py" "$R" "$A/orders/reduced-activation.json" --all
python3 "$A/packed.py" "$Q" "$A/orders/qwen-activation.json" --all
python3 "$A/packed.py" "$Q3" "$A/orders/qwen3-activation.json" --all
```

默认仅重放严格最优样例和无解证书。`--anchors` 以激活组首个节点的零基索引选组。
`--all` 同时重放恰好达到基础下界的组。只有选中组会生成证明记录。全量复核可能需要数小时。
每组使用单独目录。`--jobs 4` 允许同时处理四个组，优先启动较大的任务，报告仍按证书
中的组顺序排列。默认只运行一个任务。大型输入下，每个任务应预留数 GiB 内存。
添加 `--keep 新目录` 可保留生成的源码、证明导出和 Nanoda 配置。
**这些文件包含完整模型权重字节，请留在本地。**

若要核对编译版检查器实际读写的字节，两个命令使用同一份证书。
以下先由编译版检查器复核 Qwen2.5 的全部激活组，再用双内核重放 1260。

```sh
examples/assignment/build_order.sh
python3 "$A/orders.py" "$Q" .work/qwen-plan.json \
  --certificates "$A/orders/qwen-activation.json" --artifacts .work/qwen-raw
python3 "$A/packed.py" "$Q" "$A/orders/qwen-activation.json" \
  --anchors 1260 --compare .work/qwen-raw
```

## 从原始字节到证明

1. [OrderPacked.lean](../../Quantization/Pair/OrderPacked.lean) 用十位表示有符号字节 b
   加 128 后的数。两项相加落在 0 至 510 之间。再加 384 后，第 9 位恰在和至少为 128
   时为一。再加 127 后，第 9 位恰在和至多为 384 时为零。两次测试均无跨字段进位。
   `packed_safe` 证明这两个整行测试等价于还原后 ByteArray **每一列**都满足安全判据。
2. [OrderGather.lean](../../Quantization/Pair/OrderGather.lean) 证明临时的十五位查表
   结果与逐项查稀疏移动列表相同。对全域核验逆映射，即可证明生成的顺序是排列。
3. [OrderPackedDual.lean](../../Quantization/Pair/OrderPackedDual.lean) 核验每条已选边，
   并统计原始顺序中不安全的行对数。达到基础下界时，`tight` 直接用排列下界证明最优。
   严格样例由 `verified` 把稀疏顶点价格与奇割价格提升到完整对偶。若某行的价格
   高于它与范围外任一行配对的费用，该行必须与范围外每一行都不兼容。
   同样的推理在费用尺度为零、对偶目标为正时给出 `Impossible`。
4. 生成的 `OrderReplay.checked` 由 `decide +kernel` 规约。`Strict` 同时证明精确最小值
   和要求恰好达到基础下界的检查器对所有排列均拒绝。有解时，`OrderReplay.rewritten`
   证明重排权重的逐元素关系，以及任意激活、列、零点与拓宽累加顺序下饱和点积的精确性。
5. 脚本运行 `leanchecker`，导出并逐一核对定理根。
   [packed_export.py](packed_export.py) 从**定理命题**追溯字面量与稀疏移动列表，
   拒绝错误分块、多余高位、非零填充位、不同权重或顺序。Nanoda 在同一份导出上独立重放，
   仅允许仓库指定的 Lean 公理。

ONNX 分组、按列拼接、读文件、比较摘要和把字面量对应到模型初始化器由 Python 实现。
`--compare` 另逐字节核对 `original.s8` 和有解时的 `rewritten.s8`。逐列风险数
（`initial`）仅作诊断。无解证明无需精确统计风险数。结论限于整数点积递推。
图序列化、浮点缩放、模型质量和机器码执行均需单独验证。
