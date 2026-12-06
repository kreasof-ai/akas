"""Qwen3-VL text conditioning for Qwen-Image-2.1."""

from __future__ import annotations

from akas.models.diffusion import text_api

_text = text_api()
qwen3vl_text_graph = _text.qwen3vl_text_graph
qwen_tokenizer = _text.qwen_tokenizer


SYSTEM = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"


def tokenize(weights, text):
    """Return full encoder tokens and the system prefix to crop afterward."""
    tokenizer = qwen_tokenizer(weights)
    prompt = text if text else " "
    full = SYSTEM + f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    ids = tokenizer.encode(full, parse_special=True)
    prefix = tokenizer.encode(SYSTEM, parse_special=True)
    return ids, len(prefix)


def text_graph(weights, ids):
    return qwen3vl_text_graph(weights, ids, [36])


def context_length(token_count, prefix):
    return token_count - prefix
