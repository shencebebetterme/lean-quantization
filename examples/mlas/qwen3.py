"""Replay Qwen3-0.6B on the stock ORT CPU provider with thinking disabled."""

import json

from qwen import Example, HERE, main


def encode(tokenizer, message):
    # Single user turn, no tools or system message. This is the pinned template's
    # add_generation_prompt=True, enable_thinking=False branch.
    text = (f"<|im_start|>user\n{message}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return tokenizer.encode(text, add_special_tokens=False).ids


if __name__ == "__main__":
    pins = json.loads((HERE / "qwen3.json").read_text(encoding="utf-8"))
    main(Example("qwen3", "Qwen3-0.6B-ONNX/onnx/model_int8.onnx", "{key}/model.onnx",
                 "mlas-qwen3", encode, pins, optimized_equal=True), __doc__)
