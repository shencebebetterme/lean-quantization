# 在 AVX2 上验证 Whisper tiny.en

[English](README.md) · [完整结果](evidence/result.json) · [一个缓存值的影响](CELL.zh-CN.md) · [来源和许可证](SOURCES.md)

同一组全范围 INT8 投影分别经 oneDNN AVX2 和无符号重编码执行，**320 句中有
160 句的词元序列改变**。英文归一化后仍有 103 句文本不同。词错误数净增 22，
两组识别文本之间的最小词编辑距离之和则为 **172**。

部署前可以[检查自己的录音](#检查自己的录音)，也可以不下载模型就重放已发布的
表格，或导出三张仅使用标准 ONNX 算子的推理图。

## LibriSpeech 实测

主机为支持 AVX-512 VNNI 的 AMD EPYC 9654，采用 ONNX Runtime CPU 1.24.4。
oneDNN 行把整数投影的指令集上限设为 AVX2。六条路径使用相同的 7,345 个参考词。

| 执行路径 | 词元决策数 | 词元序列改变的句数¹ | 文本改变的句数¹ | 最少词错误数 | WER |
|---|---:|---:|---:|---:|---:|
| 发布的 FP32 图 | 9,107 | 55 | 34 | 410 | 5.5820% |
| 全范围 U8×S8，原生 ORT | 9,112 | 0 | 0 | 405 | 5.5140% |
| U8×U8 重编码，原生 ORT | 9,112 | 0 | 0 | 405 | 5.5140% |
| U8 拆成低七位与最高位，AVX2 | 9,112 | 0 | 0 | 405 | 5.5140% |
| 相邻配对饱和，AVX2 | 9,104 | 160 | 103 | 427 | 5.8135% |
| oneDNN 3.15.0 AVX2 | 9,104 | 160 | 103 | 427 | 5.8135% |

¹ 相对于重编码路径。[逐句记录](evidence/utterances.jsonl)对词和词元分别编号。
所有解码都到达 EOS。原生有符号、重编码和拆位路径的编码器状态、跨注意力缓存、
自注意力历史、原始 logits、掩码后 logits 和词元摘要逐句相同。两条饱和路径
的上述摘要也逐句一致。[oneDNN 日志校验](measure.py)覆盖 301,568 次
U8×S8→S32 的 `gemm:jit` 调用，并核对了矩阵尺寸与零点属性。

103 句差异中，47 句错误增加，32 句减少，24 句文本变化但开销相同。
例如 `6930-81414-0019` 的 11 个词中，错误从 1 个增至 5 个，首个词元已发生变化。
`1320-122617-0036` 的 37 个词中，错误则从 2 个减至 0 个。
这些数字仅描述本次配对样本，不能据此推断总体错误率或量化算法排名。

## 仅改变持久缓存会怎样

对 320 句重新运行重编码的编码器和提示词预填充，保留原始首步 logits 与自注意力状态。
用直接 AVX2 内核投影**同一份编码器输出**，在预填充之后只替换指定的跨注意力张量。
之后全部使用重编码解码器，首个词元因而完全一致。共对比 1,474,560,000 个
binary32 缓存值，其中 12,108,201 个不同。[干预实测表](cross-evidence/result.json)

| 替换策略 | 词元序列改变的句数 | 文本改变的句数 | 最少词错误数 | WER |
|---|---:|---:|---:|---:|
| 不替换 | 0 | 0 | 405 | 5.5140% |
| 仅 K | 20 | 9 | 403 | 5.4867% |
| 仅 V | 22 | 17 | 398 | 5.4187% |
| K 与 V | 29 | 19 | 398 | 5.4187% |

汇总 WER 略有下降，但部分语句变差。[一个 V 缓存值](CELL.zh-CN.md)在缩放前
相差 720 个整数计数。仅在第 12、13 步替换它，首个受影响的词元出现在第 15 步。
64 种单次替换均未改变任何词元。第 13 步后只恢复自注意力缓存，后续所有 logits
就与基线逐字节相同。

## 不下载模型或音频的重放

在仓库根目录使用 Python 3.13 与仓库指定的 Lean 工具链。第一条命令核对三组表格及
对照关系，第二条命令重放主表的最小编辑证明，第三条运行全部证明和反例测试。

```sh
python3 examples/asr/evidence.py --uid 6930-81414-0019
python3 examples/asr/proof.py
examples/asr/check.sh
```

还可以在独立环境安装 `jiwer==4.0.0 rapidfuzz==4.0.1`，运行
`python examples/asr/evidence.py --jiwer`。这一常用 ASR 指标工具复现了三张表
共 80 条路径的词编辑总数与 WER。直接对本地归一化字符串复核也得到了相同结果。

若 Lake 路径中有 `leanexport` 和 `nanoda_bin`，可在脚本或证明命令后加
`--nanoda`。生成的 Lean 源码位于 `.work/asr/replay`。
[主表](evidence/verified.json)、[跨注意力](cross-evidence/verified.json)和
[单个缓存位置](cell-evidence/verified.json)均附独立重放记录。

## 重现实验

需要支持 AVX2 的 Linux x86-64 主机、C++17 编译器、CMake、binutils 与数 GB
本地空间。[固定版本的输入](assets.json)共约 618 MB，另需少量编译头文件。
三张 FP32 图均在本地转换，无需 PyTorch 或 GPU。请将 `.work/asr` 中的生成文件
保留在本地。

```sh
python3.13 -m venv .work/asr-env
source .work/asr-env/bin/activate
python -m pip install --only-binary=:all: -r examples/asr/requirements.txt
JOBS=4 examples/onednn/build.sh

asr=examples/asr/run.py
python "$asr" fetch
python "$asr" prepare --offline --onednn-prefix .work/onednn-3.15/install
python "$asr" recode --offline
python "$asr" measure --offline
python "$asr" cross --offline
python "$asr" cell --offline
python "$asr" report --offline
python "$asr" compare
python examples/asr/proof.py --evidence .work/asr/run/evidence
```

- [oneDNN 构建](../onednn/build.sh)用于生产后端对照。省略该行以及
  `--onednn-prefix` 参数可以只比较五条路径。快速验证时，在新的 `--out`
  目录中给 `measure` 和 `cross` 均传入 `--per-speaker 1`。单独重新下载、
  重新导出的 40 句五路径对照与主实验全部对应。
- `report` 把表格写入 `.work/asr/run`。用 `proof.py --evidence` 可核验任意一张新表。
  `compare` 要求完整发布配置及轨迹严格匹配。主机差异可能影响浮点执行或 CPU
  内核选择。若延迟变化无法重现，探索性的 `cell` 命令会停止并报错。
- 可部署的三个文件为 `encoder.recode.onnx`、`decoder.recode.onnx` 和
  `decoder_with_past.recode.onnx`。它们保持有符号图的输入输出契约，仅使用标准
  ONNX 算子。`raw`、`split` 和 `dnnl` 对照载入共享[插件](../avx2/kernel.cc)。
- `recode --nanoda` 独立重放三份权重证明。
  `python examples/asr/test_backend.py` 测试输入约束、日志和缓存。

## 检查自己的录音

仅需先执行 `prepare` 和 `recode`。请使用不超过 30 秒的 16 kHz 单声道 WAV 或
FLAC 语音以及 UTF-8 参考文本。每次比较使用新的证据目录。

```sh
python examples/asr/run.py clip voice.wav reference.txt --offline \
    --against raw --evidence .work/asr/private-case
python examples/asr/proof.py --evidence .work/asr/private-case
```

用 `--against signed` 比较两张原生图，或传入 `--against split`、
`--against dnnl` 切换对照。`--show-text` 在本地打印归一化识别结果，
默认只显示指标。证据仍包含长度、重复模式和摘要，应按敏感数据处理。

## 实验协议与证明边界

1. 对固定的 **LibriSpeech test-clean** Parquet 中 2,620 行，按说话人分组，
   对 ASCII 语句 ID 算 SHA-256，每人取哈希最小的 8 句，再按文件顺序执行。
   选择过程只使用 ID，覆盖 40 人。入选语句均在 30 秒内，无跳过项，总时长
   2,762.605 秒。每次仅处理一句。
2. [转换](export.py)使用 ORT 动态全范围 QInt8，逐输出通道量化，仅转换右操作数
   为常量的 MatMul，不执行图预处理。编码器、预填充和缓存解码图分别含 24、40、
   32 个转换位置。两张解码图的重复位置各自计数。[静态检查器](../avx2/guard.py)
   发现 178,809 对权重对某些字节输入有饱和风险。卷积、注意力分数乘法和词表
   投影保持浮点。另见 [oneDNN 的 INT8 范围说明](https://github.com/uxlfoundation/oneDNN/blob/v3.15/doc/advanced_topics/int8_computations.md)。
3. [权重检查器](../../scripts/linear_recode.py)在外部比较 ONNX 图结构并提取数组。
   Lean 核验了 **24,772,608 个权重与 50,688 个零点**加 128 的重编码，以及
   相应的去零点整数点积恒等式。结论不包括与 FP32 等价。
4. [解码](recognize.py)使用 ORT 基本优化，编码器和预填充各用 3 个算子内线程，
   缓存步骤 1 个线程。输入是补齐至 80 × 3,000 的 Whisper log-Mel 特征。
   提示词元为 50257、50362。执行固定抑制列表并屏蔽大于 50256 的 ID，
   首步额外屏蔽 220 与 EOS。贪心生成直至 EOS 或 128 个词元。未使用束搜索、
   温度回退、时间戳或长音频拼接。
5. 每个掩码后的分数行均先经[编译的 Lean 检查器](../../Quantization/Greedy.lean)
   核验，再释放。主实验覆盖 54,651 次决策、**2,834,419,464** 个 binary32 分数。
   [Mask.lean](Mask.lean)证明了在掩码准确且有限哨兵严格较低的条件下，选中的是
   最早达到最大值的合法词元。复核完整分数需要重跑推理和本机程序。
6. 参考与输出采用相同的 Whisper 英文归一化器。WER 为逐句最少插入、删除与替换
   次数之和除以参考词总数。[Edit.lean](Edit.lean)证明滚动动态规划达到这个最小值，
   并证明保持相等关系的句内重编号不改变开销。可移植内核证书覆盖重编号后的
   序列、停止条件、最少编辑次数、文本差异和首次不同的词元位置。
   提取、归一化和重编号过程依赖外部软件。证明不包含分词器、浮点执行、
   后端调度或语音模型本身。
