# MobileNetV2 data and attribution

The original model, image and labels are downloaded only for the runtime experiments. The [Coral test data repository](https://github.com/google-coral/test_data/tree/104342d2d3480b3e66203073dac24f4e2dbb4c41) supplies these files at commit `104342d2d3480b3e66203073dac24f4e2dbb4c41`. See its [license](https://github.com/google-coral/test_data/blob/104342d2d3480b3e66203073dac24f4e2dbb4c41/LICENSE) and [per-asset credits](https://github.com/google-coral/test_data/blob/104342d2d3480b3e66203073dac24f4e2dbb4c41/COPYRIGHT).

| Original file | SHA-256 |
|---|---|
| [tf2_mobilenet_v2_1.0_224_ptq.tflite](https://github.com/google-coral/test_data/blob/104342d2d3480b3e66203073dac24f4e2dbb4c41/tf2_mobilenet_v2_1.0_224_ptq.tflite) | `5d3137241276e79c86d14a74fe43581398ae0e815191d3dba45495b810840e8c` |
| [grace_hopper.bmp](https://github.com/google-coral/test_data/blob/104342d2d3480b3e66203073dac24f4e2dbb4c41/grace_hopper.bmp) | `c43444bf3b1b1e3080551ca194bd231da4b67f20fc91454502915a6b806b614f` |
| [imagenet_labels.txt](https://github.com/google-coral/test_data/blob/104342d2d3480b3e66203073dac24f4e2dbb4c41/imagenet_labels.txt) | `b8aaeb5630c62626a7d124a05c0e14230a7ffdd2136a31d0190a4fb71c1d82f1` |

The model and label extracts come from Google Coral under [Apache License 2.0](LICENSE-CORAL.txt). The evidence includes derived layer limits, quantization parameters, one 27-element filter and its bias, measured logits, output codes and selected label names. The offline explorer embeds the 32 signed filters and 32 little-endian biases from the first convolution (992 bytes) and a copy of the Apache license. The compressed [channel table](https://github.com/shencebebetterme/lean-quantization/blob/main/examples/litert/channels.csv.gz) contains 18,057 signed biases, input, weight and output scale bit patterns, and derived multipliers and right shifts. Its uncompressed SHA-256 is `9514c4ae1c2e6c64ca4b9fe3338b4baeb9c2f8d574c6ed56f01a53e85aaaa4db`. The scripts transform the integer classifier body into TOSA and compile it with IREE. Exported graphs contain the trained weights.

The photograph of Grace Hopper is credited to the U.S. Naval History and Heritage Command, NH 96919-KN, marked public domain in the Coral credits. The preprocessing uses a centered square crop with bicubic resampling or a full-frame bilinear resize. The certificate includes the 3×3 RGB patch corresponding to one output position on the crop. The offline explorer contains the 224×224 RGB crop.

The experiments are independent measurements. The rounding substitutions and single-element intervention are constructed for this study.
