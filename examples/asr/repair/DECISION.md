# Locked patch · 保留集评测前锁定的补丁

The [plan](PLAN.md) was pushed at [3c409ab](https://github.com/shencebebetterme/lean-quantization/tree/3c409ab6c8fb49cf4f92f99f7c4ef4843db37feb/examples/asr/repair) before the first selective trial.
The 160 held-out utterances have not been decoded at this checkpoint.

* Lock **[2, 3]**, encoder layer 0 self-attention **K** and **output** projections,
  nodes 196 and 245. Leave both decoder files byte-for-byte unchanged.
* On exploratory anchor **4970-29095-0002**, no change and all 64 one-projection
  changes miss at least one of the 13 normalized words. The first pair recovers them all. Its
  greedy token sequence has 18 decisions including EOS, against 17 for complete
  recoding. There is one extra comma starting at zero-based step 3.
* Failures of all singletons and the global two-projection payload floor certify
  minimality for this target. The selected pair touches 294,912 weights and 768
  zero points, **295,680** of 24,823,296 INT8 coefficients in the three files.
  More than one pair may be optimal. Only one pair was measured.
* Among the six deliberately selected regressions the pair restores anchors
  0, 2, 4, 5. Anchor 3 recovers with K alone and fails with both. No assumption
  of monotone improvement enters the [theorem](Optimal.lean).

[Search observations](decision/search.json) cover 66 × 6 complete decoding
runs with 183,285 checked oneDNN calls. [Graph fingerprints](decision/graphs.json)
bind the signed, portable mixed and two controlled routes. [Kernel replay](decision/verified.json)
establishes the normalized-word minimum relative to these captured hypotheses
and candidate actions. Execution, the normalizer and aliasing are trusted.

开发集事后选出的目标句为 4970-29095-0002。空方案和全部 64 种单项修正均失败，
首个二投影组合恢复全部 13 个归一化词。原始词元多一个逗号，故不声称逐字符等价。
锁定编码器首层自注意力 K 与输出投影，改动 295,680 个系数，解码器两文件保持原样。
仅实测一对组合，最小性不意味着唯一性。此节点尚未对 160 条保留语音做任何推理。
