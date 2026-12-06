"""Qwen3-VL text conditioning for FLUX.3 Image Klein."""

from __future__ import annotations

from akas.models.diffusion import text_api

_text = text_api()
qwen3vl_text_graph = _text.qwen3vl_text_graph
qwen_tokenizer = _text.qwen_tokenizer


TAPS = (4, 8, 12, 16, 20, 24, 28, 32)
PAD_ID = 151643


def token_ids(weights, text):
    tokenizer = qwen_tokenizer(weights)
    prompt = text if text else " "
    full = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return tokenizer.encode(full, parse_special=True)


def pad_ids(ids):
    length = context_length(len(ids))
    return list(ids) + [PAD_ID] * (length - len(ids))


def text_graph(weights, ids, real_tokens=None):
    return qwen3vl_text_graph(weights, ids, TAPS, real_tokens=real_tokens)


def context_length(token_count):
    return min(4096, ((token_count + 79) // 80) * 80)
