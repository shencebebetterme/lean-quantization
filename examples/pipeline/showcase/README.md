# Four Lean projects, offline

Download [index.html](index.html) with the **Download raw file** button and open the saved file in a browser. The script and its small data tables live in that single file. No server, login, package installation or network requests are required to use the controls. Links to source code require repository access. Switch between Chinese and English in the header.

[下载 HTML](index.html) 后直接在浏览器打开。四个项目的检查结果都在同一份文件内，交互无需联网。进入「量化转换 → 手写数字」，可按类型检查 40 个发生变化的预测，含原始测试行号、输入特征和逐项分数。点开代码链接则需要对应仓库的访问权限。

Select **Quantization → Digits**, or append `#mode=digits` to the local file URL, to inspect all 40 changed predictions. The default example is test row 154. The page contains 8 × 8 feature intensities for just these changed rows and their derived scores. E. Alpaydin & C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [cohort proof and model](../../digits/README.md).

| Project | Experiment | Evidence |
|---|---|---|
| Quantization | Select any signed input, change the output zero point, compare a pair of scores or inspect the saturation flag | [CLI and proofs](../../../README.md), [ArgMax](../../argmax/README.md) and [RVV](../../rvv/README.md) |
| StableHLO | Place a single 1 in a 4 × 4 key matrix, then change the contraction axis | [Operand witness and CPU replay](https://github.com/shencebebetterme/lean-stablehlo/blob/main/tools/replay_qkt.py) |
| Safetensors | Inspect a normalization weight in each shard or locate any of 152,064 embedding rows | [Pinned Qwen measurements](https://github.com/shencebebetterme/lean-safetensors/blob/main/docs/hub.md) and [row proofs](https://github.com/shencebebetterme/lean-safetensors/blob/main/examples/QwenRows.lean) |
| Arrow | Change the candidate validity mask and replace two bytes hidden under null | [Physical slot and first mismatch](https://github.com/shencebebetterme/lean-apache-arrow/blob/main/Arrow/Compare.lean) |

The page displays recorded CLI results and computes the selected observation locally. Browsing it does not run Lean. The [batch proof](../AllRows.lean) checks all 1,797 digit rows from integer features and model parameters. Only the 40 changed digit examples are embedded here. The first quantization grid uses [the shared fixture](../README.md). Changing its output offset reuses the same byte positions with a different set of quantizer parameters. The large attention example is symbolic. Only the small 4 × 4 slice is evaluated numerically. The Qwen model section contains aggregate dimensions, four range examples and the embedding matrix layout. It contains no weight values. Append `#tab=safetensors&mode=embedding` to open the row planner.

## Refresh and test

Run from the lean-quantization root with the three sibling repositories present. The default [refresh script](refresh.py) constructs the fixture, runs the Lean CLIs and checks that the embedded evidence matches. It uses the recorded model data unless given a live report. Drop `--check` to update the embedded tables.

```sh
python3 examples/pipeline/showcase/refresh.py --check
# Optional field check
python3 ../lean-safetensors/examples/hub.py qwen7b --list > /tmp/verified-qwen.json
python3 examples/pipeline/showcase/refresh.py --check --hub-report /tmp/verified-qwen.json
```

The full [verification driver](../verify.py) already includes these checks, with live metadata enabled only by `--hub`. The refresh script always replays the compiled decision gate on all 1,797 rows. Passing `--all --digits` to the driver also checks the 40 recorded glyphs against test features in the pinned archive, and all decisions against both graph runtimes. The optional browser test uses a separate Python environment with Playwright and Chromium.

```sh
python -m pip install playwright==1.66.1
python -m playwright install chromium
python examples/pipeline/showcase/check_browser.py
```

Alternatively, set `CHROME_BIN` to an existing Chromium executable. The test runs offline, checks external request attempts, exercises the keyboard and interactive controls, sweeps all 65,536 input pairs and 152,064 embedding rows, and checks both languages at 11 widths between 320 and 1,600 pixels.
