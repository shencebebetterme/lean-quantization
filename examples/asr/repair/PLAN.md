# Frozen selective-repair protocol · 局部修正规则

This plan precedes all selective-repair trials. The earlier [320 utterances](../evidence/)
are exploratory data. No model output or transcript from the 160 holdout IDs
was used to select a patch. Their speakers are shared with development.
[plan.json](plan.json) fixes the IDs and projections. [plan.py](plan.py)
reconstructs them using the earlier captures, signed graph bytes and audio headers.

1. **Six development anchors.** Use the shortest recoded sequences (including
   EOS, ties by utterance ID) from different speakers, among utterances with
   at least eight normalized reference words where the U8 recode was exact
   and oneDNN AVX2 had errors. Success means equality of **every** normalized
   word to both the reference and the recoded text. Report token equality separately.
2. **64 logical projections.** Tie the prefill and cached copies of each
   identically named projection, requiring identical signed weight and
   zero-point arrays. Include all encoder, prompt and cached MatMulInteger
   sites. An intervention changes a selected projection from oneDNN AVX2
   U8×S8 to standard ORT U8×U8 with +128 on B and its zero points. All
   other integer projections retain the original oneDNN AVX2 route.
   No changes to prompts, masks, activation quantization, scales or biases.
3. **Costs.** Minimize logical projection count, then the number of changed
   INT8 weight and zero-point elements across the three files. One
   coefficient counts as one byte. Count separate stored copies. Exclude
   protobuf metadata and packaging. This measures payload touched, not speed.
4. **Exploratory search.** Measure the empty patch and all 64 singletons.
   If a singleton restores all six, take the cheapest such singleton.
   Otherwise test distinct pairs in ascending payload order, ties by ascending
   ID tuple. Stop at the first pair whose set of restored anchors is not
   covered by any single intervention. Among its restored subsets select
   the first uncovered one ordered by size and then ascending anchor indices.
   If no pair qualifies, take the singleton restoring the most anchors,
   breaking ties by byte count then ID. Report failure if none recover.
   The resulting target subset is deliberately chosen after exploration.
   A minimum certificate is relative to that fixed target and these actions.
5. **One locked transfer test.** Commit the selected patch before evaluating
   the holdout. Exclude the original 320 IDs. For each speaker take the
   four smallest remaining SHA-256 hashes of ASCII IDs passing the unchanged
   single-window admission rule (mono 16 kHz, at most 30 s). Restore file
   order. Evaluate the same 160 utterances under direct AVX2, the selected
   intervention and full recoding. Report restorations to recoded text,
   newly broken matches, net disagreement, token changes, and corpus WER
   against reference words. An equivalent arithmetic control may check the
   chosen intervention. No further selection on the holdout.

此前 320 句用于探索。新保留集按每名说话人尚未使用且符合 30 秒单窗条件的
语句 ID 哈希选 4 句，共 160 句。两组说话人重合。冻结方案时仅查看新语句的
ID、说话人编号与音频头。修正搜索以原有样本中 6 名说话人的回归语句为锚点，
要求全文归一化后逐词恢复。相同训练投影在预填充和增量解码中的副本一起改写。
先实测空方案和 64 个单投影，再按改写字节数、编号顺序找出首个能恢复单次
修正无法同时覆盖的锚点集合的二投影方案。最小性针对事后选定的目标和规定动作。
保留集评测前提交候选并锁定，随后检查完全恢复、新增差异和参考词错误率，不再调参。
