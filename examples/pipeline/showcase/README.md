# Four verification examples, offline

Download [index.html](index.html) with the **Download raw file** button and open the saved file in a browser. The script and its small data tables live in that single file. No server, login, package installation or network requests are required to use the controls. Links to source code require repository access. Switch between Chinese and English in the header.

[下载 HTML](index.html) 后直接在浏览器打开。四项实验的检查结果都在同一份文件内，交互无需联网。点开代码链接则需要对应仓库的访问权限。

| Project | Experiment | Evidence |
|---|---|---|
| Quantization | Select any signed input, change the output zero point, compare a pair of scores or inspect the saturation flag | [CLI and proofs](../../../README.md), [ArgMax](../../argmax/README.md) and [RVV](../../rvv/README.md) |
| StableHLO | Place a single 1 in a 4 × 4 key matrix, then change the contraction axis | [Operand witness and CPU replay](https://github.com/shencebebetterme/lean-stablehlo/blob/main/tools/replay_qkt.py) |
| Safetensors | Inspect an inclusive HTTP byte range for a normalization weight in each of four shards | [Pinned Qwen measurements](https://github.com/shencebebetterme/lean-safetensors/blob/main/docs/hub.md) |
| Arrow | Change the candidate validity mask and replace two bytes hidden under null | [Physical slot and first mismatch](https://github.com/shencebebetterme/lean-arrow/blob/main/Arrow/Compare.lean) |

The page displays recorded CLI results and computes the selected observation locally. Browsing it does not run Lean. The first quantization grid uses [the shared fixture](../README.md). Changing its output offset reuses the same byte positions with a different set of quantizer parameters. The large attention example is symbolic. Only the small 4 × 4 slice is evaluated numerically. The model section contains aggregate dimensions and four range examples. It contains no weight values.

## Refresh and test

Run from the lean-quantization root with the three sibling repositories present. The default [refresh script](refresh.py) constructs the fixture, runs the Lean CLIs and checks that the embedded evidence matches. It uses the recorded model data unless given a live report. Drop `--check` to update the embedded tables.

```sh
python3 examples/pipeline/showcase/refresh.py --check
# Optional field check
python3 ../lean-safetensors/examples/hub.py qwen7b --list > /tmp/verified-qwen.json
python3 examples/pipeline/showcase/refresh.py --check --hub-report /tmp/verified-qwen.json
```

The full [verification driver](../verify.py) already includes these checks, with live metadata enabled only by `--hub`. The optional browser test uses a separate Python environment with Playwright and Chromium.

```sh
python -m pip install playwright==1.66.1
python -m playwright install chromium
python examples/pipeline/showcase/check_browser.py
```

Alternatively, set `CHROME_BIN` to an existing Chromium executable. The test runs offline, checks external request attempts, exercises the keyboard and interactive controls, sweeps all 65,536 input pairs and checks both languages at 11 widths between 320 and 1,600 pixels.
