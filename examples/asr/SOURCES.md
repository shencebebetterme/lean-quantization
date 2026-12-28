# Sources and transformations · 来源与改动

[Asset sizes, SHA-256 values and immutable download URLs](assets.json)

| Material | Pinned source | Attribution and license |
|---|---|---|
| Whisper tiny.en ONNX models, feature extractor configuration, tokenizer, normalizer and generation profile | [onnx-community/whisper-tiny.en, revision 794207f](https://huggingface.co/onnx-community/whisper-tiny.en/tree/794207fec2761281fe63a23a94b7e9f53a4efbc1) | ONNX Community, derived from [OpenAI Whisper tiny.en](https://huggingface.co/openai/whisper-tiny.en). The [ONNX model card](https://huggingface.co/onnx-community/whisper-tiny.en) lists [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). |
| LibriSpeech ASR, English read speech, test-clean | [OpenSLR 12](https://www.openslr.org/12), [Parquet edition, revision 71cacbf](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test) | Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, [LibriSpeech, ICASSP 2015](https://doi.org/10.1109/ICASSP.2015.7178964), derived from LibriVox readings. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| ONNX Runtime CPU and build headers | [Microsoft ONNX Runtime 1.24.4](https://github.com/microsoft/onnxruntime/tree/v1.24.4), [header pins](../avx2/assets.json) | [MIT](https://github.com/microsoft/onnxruntime/blob/v1.24.4/LICENSE) |
| oneDNN CPU matmul | [oneDNN 3.15](https://github.com/uxlfoundation/oneDNN/tree/v3.15), [build and checksum](../onednn/build.sh) | [Apache 2.0](https://github.com/uxlfoundation/oneDNN/blob/v3.15/LICENSE) |
| Log-Mel features and English text normalization | Hugging Face Transformers 4.57.3, [feature extraction](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/whisper/feature_extraction_whisper.py), [English normalizer](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/whisper/english_normalizer.py) | [Apache 2.0](https://github.com/huggingface/transformers/blob/v4.57.3/LICENSE) |

The live scripts download pinned assets, quantize the three FP32 graphs
locally, rewrite integer projections and run single-utterance recognition.
They select a subset of the speech corpus, normalize words and replace
words and tokens with per-utterance integers. The resulting tables retain
public utterance IDs, durations, hashes, equality patterns, measurements
and selected numerical intermediates. The LibriSpeech-derived annotations
retain CC BY 4.0 attribution. No audio, transcript strings, model files or
pretrained weight tensors are included here.

实测脚本下载固定版本的输入，在本地量化三张 FP32 图、改写整数投影并逐句识别。
我们对朗读语音子集的参考文本和输出做英文归一化，再把词和词元分别替换成
句内编号。发布表保留公开语句 ID、时长、摘要、相等关系、测量值和部分数值中间量。
源于 LibriSpeech 的标注保留 CC BY 4.0 署名。目录中不含音频、转录字符串、
模型文件或预训练权重张量。
