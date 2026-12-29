# 转置后的量化尺度属于哪个通道？

[English](README.md) · [项目首页](../../README.zh-CN.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-quantization)

部署时把有符号 INT8 的 QuantizeLinear → DequantizeLinear（QDQ）移到 Transpose 之后，逐通道量化的轴也应随之移动。这里输入按 NCHW 排列，形状为 `[1,3,3,2]`。置换 `[0,2,3,1]` 产生 NHWC 形状 `[1,3,2,3]`。通道和高度都是 3，尺度向量错绑到高度维也能通过形状检查。

原图先做 QDQ，再将量化编码 Q 和反量化值 DQ 分别转置。候选图先转置输入，再做 QDQ。故障图故意漏写两个算子的新轴，从而沿用 ONNX 默认轴 1，正确轴应为 3。ONNX 参考解释器和 ONNX Runtime CPU 在关闭及开启全部图优化时，都忠实执行了各自的图。

| 实测图对 | 归一化后的轴 | 错读通道 | 校准编码变化 | 校准反量化值变化 | 探针反量化值变化 |
|---|---|---:|---:|---:|---:|
| [NCHW 转 NHWC](nchw.json) | 1 → 3，写作 −1 | 0/18 | 0 | 0 | 0 |
| [NHWC 转 NCHW](nhwc.json) | 3 → 1，默认值 | 0/24 | 0 | 0 | 0 |
| [漏写目标轴](omitted.json) | 1 → 1，默认值 | 12/18 | 12 | 0 | 7 |

第一份校准输入都是 1/2 的正整数倍，在每个尺度下均能精确表示，也不会被截断。探针包含恰好居中的舍入和饱和情形。输出位置 1 读取输入位置 6，值为 1/8。正确的通道 1 用 1/4 作除数，商 1/2 舍入到偶数 0，加上零点 −3，编码为 −3，反量化得到 0。按高度错选通道 0 时，除数变成 1/8，加上零点 5，编码为 6，反量化得到 1/8。把两个算子的轴都恢复成 −1，就得到表中第一组结果。

## 离线复验

在项目根目录使用 Lean 4.35.0 和 Python 3.10+ 执行。

```sh
lake --wfail build Quantization.QAxis
out=$(mktemp -d)
python3 -S scripts/qdq_axis.py examples/axis/nchw.json --write "$out/Good.lean"
python3 -S scripts/qdq_axis.py examples/axis/nchw.json --verify "$out/Good.lean"
for mode in --write --verify; do
  status=0
  python3 -S scripts/qdq_axis.py examples/axis/omitted.json "$mode" "$out/Bad.lean" || status=$?
  test "$status" -eq 1 || exit 1
done
```

| 退出码 | 含义 |
|---|---|
| 0 | 类型化记录满足通道搬移和运行时检查。 |
| 1 | 经内核复验的拒绝，原因为 `axis_mismatch`、`channel_parameter_mismatch` 或 `runtime_mismatch`。 |
| 2 | 记录畸形、输入超出范围、证书缺失或错配、文件读写或 Lean 复验失败。 |

直接检查、签发、核验证书三种调用对同一有效记录返回相同的 JSON 报告与退出码。`--write` 要求文件尚不存在。`--verify` 先从记录重新生成证明，再逐字节比对。证书包含完整 JSON 的 SHA-256、两套量化参数、两组输入和 12 份实测输出。多一个换行也会改变证书。只有现场生成的源码会交给 `lean --trust=0`。[离线测试](../../tests/axis_replay.py)检查三份证明之间全部六种错配，在待验文件后追加可执行 Lean 代码以确认不会执行，并逐项扰动各运行时的观测。

## Lean 证明了什么

- [布局证明](../../Quantization/QAxis/Layout.lean)重建行主序地址，证明读写映射互逆，每个输入恰好被读取一次。通道数至少为二时，所有输出位置上的通道编号都保持相同，必有 `perm[targetAxis] = sourceAxis`。
- [Quantizer.identifiable](../../Quantization/QAxis/Quantizer.lean)先用输入 0 恢复零点，再选择一个不会溢出的相邻编码确定尺度。这里同时使用量化编码和反量化值。
- [Plan.aligned_iff 与 Trace.check_iff](../../Quantization/QAxis.lean)在合法图对上给出充要条件。轴映射和两个参数向量决定了每个位置的通道编号能否保持，以及**任意整数网格输入**的量化编码与反量化值能否保持。记录检查还用原图精确模型核对每组输入的六份实测输出。证书从闭合的检查定理和 `Trace.sound` 推出 `AxisReplay.result`。
- 即使拒绝，`AxisReplay.counts` 仍核对总位置数、错读通道数与四项参考结果差异计数。针对漏写轴，Lean 还核对每张图自己的执行结果、校准 DQ 列表相等及探针首处反例。拒绝只否定本项严格约定。当[不同通道的系数都相同](../../tests/QAxis.lean)时，通道读错也可以让任意输入的数值输出都不变。

运行 `python3 -S tests/axis_pair.py` 可[独立比较三份类型化记录](../../tests/axis_pair.py)。测试证明前两份检查输入确实不同，漏写轴的记录仍保留第一份的布局、源参数、两组输入和源图观测。随后跨记录核对 ORT 全优化输出，并用恒为 2/16 的输入直接否定保持性。测试还运行 `leanchecker`，再用 Nanoda 复验 21 个定理入口。

## 在 CPU 上重新采集

记录使用 Linux x86-64 和 CPython 3.13.2。[采集脚本](../../scripts/capture_axis.py)接受尚不存在或为空的输出目录。三份记录共运行 36 次。

```sh
out=$(mktemp -d)
python3.13 -m venv "$out/venv"
py="$out/venv/bin/python"
"$py" -m pip install --only-binary=:all: numpy==2.1.3 onnx==1.20.1 onnxruntime==1.24.4
"$py" scripts/capture_axis.py "$out/fresh"
for i in nchw nhwc omitted; do
  cmp "examples/axis/$i.json" "$out/fresh/$i.json" || exit 1
done
"$py" tests/axis_backends.py
```

[额外对照](../../tests/axis_backends.py)遍历秩 2–4、各维长度为 2 的全部轴置换和源轴选择，还覆盖秩 5 和 6、64 通道、单独改动尺度或零点，以及重复系数。244 对图共执行 2,928 次，获得 45,360 对编码与反量化值，均与各自图的 Python 有理数运算相符。完整实测为 244 对图全部签发并复验了证书，其中 123 对被拒绝。默认只对六份边界或重复系数记录执行 Lean 检查。运行 `"$py" tests/axis_backends.py --all-certificates` 可复验全部图对。

要试自己的方案，给 `--case` 提供包含 `plan`、`calibration`、`probe` 的 JSON，后两项是按行展开的输入数组。下例沿用上面的环境，故意在系数完全相同时保留旧轴。

```sh
cat >"$out/case.json" <<'JSON'
{
  "plan": {
    "shape": [2, 2], "perm": [1, 0],
    "source": {"axis": 0, "steps": [2, 2], "zeros": [-5, -5]},
    "target": {"axis": 0, "steps": [2, 2], "zeros": [-5, -5]}
  },
  "calibration": [1, 2, 3, 4],
  "probe": [-32768, -3, 5, 32767]
}
JSON
"$py" scripts/capture_axis.py "$out/custom" --case "$out/case.json"
status=0
python3 -S scripts/qdq_axis.py "$out/custom/custom.json" || status=$?
test "$status" -eq 1
```

把目标轴改为 `1` 或 `null`（省略）即可通过。每次采集请使用新目录。

## 证据边界

这条有界 L5 路径使用固定格式的 ONNX 文本、opset 23、IR 10、静态秩 2–6，要求各维为正、元素不超过 64、通道数至少为 2。每张图内的 Q 和 DQ 共用轴、尺度向量和有符号字节零点。负轴从末尾计数。输入为 1/16 单位的有符号 16 位整数。尺度以同样单位记录，只接受 1 至 256 间的二次幂。反量化结果的单位也是 1/16。JSON 最大 64 KiB。

采集脚本用已检查的整数构造两种固定图，并把 Q 暴露为图输出。离线工具核对记录中的 ONNX 文本是否符合参数方案。可信边界包括解码、构图、图解析、SHA-256，以及采集数据的归属和完整性。Lean 核对精确算术与类型化记录，结论不外推到一般 binary32 舍入、任意外部模型、其他优化路径、GPU 或已部署二进制文件。
