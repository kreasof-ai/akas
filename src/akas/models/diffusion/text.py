"""Shared Qwen text primitives for image conditioning."""

from __future__ import annotations

import numpy as np

from akas.graph import Graph
from akas.models.diffusion.layers import Builder
from akas.models.diffusion.weights import ArrayWeights


def rope_tables(positions, axes_dim, theta, *, interleaved):
    """Cosine/sine for concatenated rotary axes, in axis order."""
    positions = np.asarray(positions, dtype=np.float32)
    if positions.ndim == 1:
        positions = positions[:, None]
    cos, sin = [], []
    for axis, dim in enumerate(axes_dim):
        half = dim // 2
        frequency = theta ** (-2 * np.arange(half, dtype=np.float32) / dim)
        angle = positions[:, axis : axis + 1] * frequency[None, :]
        cos.append(np.cos(angle).astype(np.float32))
        sin.append(np.sin(angle).astype(np.float32))
    return np.concatenate(cos, axis=1), np.concatenate(sin, axis=1)


def qwen3vl_rope_tables(positions, head_dim=128, theta=5000000.0):
    """Qwen3-VL interleaved multi-axis RoPE for text-only token positions.

    Qwen3-VL's IMROPE layout rotates pairs (61, 62) with the fourth
    position axis, which is zero for text tokens.
    """
    positions = np.asarray(positions, dtype=np.float32)
    half = head_dim // 2
    frequency = theta ** (-2 * np.arange(half, dtype=np.float32) / head_dim)
    angle = positions[:, None] * frequency[None, :]
    cosine = np.cos(angle).astype(np.float32)
    sine = np.sin(angle).astype(np.float32)
    cosine[:, 61:63] = 1.0
    sine[:, 61:63] = 0.0
    return cosine, sine


def _copy_output(graph, value, name):
    out = graph.buffer(name, value.shape, value.dtype, role="output")
    graph(
        "copy_buffer",
        dict(n=int(np.prod(value.shape)), dtype=value.dtype),
        value.view((int(np.prod(value.shape)),)),
        out.view((int(np.prod(value.shape)),)),
    )
    return out


def _qwen3vl_config(weights):
    metadata = weights.gguf.metadata
    arch = "qwen3vl"

    def integer(name):
        return int(metadata[f"{arch}.{name}"])

    return dict(
        layers=integer("block_count"),
        width=integer("embedding_length"),
        ff=integer("feed_forward_length"),
        heads=integer("attention.head_count"),
        kv_heads=integer("attention.head_count_kv"),
        head_dim=integer("attention.key_length"),
        eps=float(metadata[f"{arch}.attention.layer_norm_rms_epsilon"]),
        theta=float(metadata.get(f"{arch}.rope.freq_base", 5000000.0)),
        vocab=weights.info("token_embd.weight").shape[0],
    )


def qwen3vl_text_graph(weights, token_ids, out_layers, real_tokens=None):
    """Compose a text-only Qwen3-VL encoder with unnormalized layer taps.

    Padded tokens use position 1 and are excluded as attention keys, matching
    the tokenizer/attention-mask path used by the image model families.
    """
    c = _qwen3vl_config(weights)
    n = len(token_ids)
    real_tokens = n if real_tokens is None else real_tokens
    graph = Graph(contract="reference")
    builder = Builder(graph, weights, derived=ArrayWeights())
    tokens = graph.buffer("tokens", (n,), "int32", role="input")
    positions = np.arange(n)
    positions[real_tokens:] = 1
    if c["layers"] == 36:
        cos, sin = qwen3vl_rope_tables(positions, c["head_dim"], c["theta"])
    else:
        cos, sin = rope_tables(
            positions, [c["head_dim"]], c["theta"], interleaved=False
        )
    cos = builder.constant("derived.text.cos", cos)
    sin = builder.constant("derived.text.sin", sin)
    residual = graph.buffer("residual", (n, c["width"]), "float32")
    from akas.ops.vocabulary.definition import embed

    embed(
        graph,
        tokens,
        weights.linear(graph, "token_embd.weight"),
        residual,
        rows=n,
        width=c["width"],
        vocab=c["vocab"],
    )
    taps = {}
    wanted = set(out_layers)
    for layer in range(c["layers"]):
        prefix = f"blk.{layer}."
        normal = builder.rms(
            residual,
            weights.constant(graph, prefix + "attn_norm.weight"),
            eps=c["eps"],
            name=prefix + "input_norm",
        )
        q = builder.linear(normal, prefix + "attn_q.weight")
        k = builder.linear(normal, prefix + "attn_k.weight")
        v = builder.linear(normal, prefix + "attn_v.weight")
        q = builder.rms(
            q.view((n * c["heads"], c["head_dim"])),
            weights.constant(graph, prefix + "attn_q_norm.weight"),
            eps=c["eps"],
            name=prefix + "q_norm",
        ).view((n, c["heads"], c["head_dim"]))
        k = builder.rms(
            k.view((n * c["kv_heads"], c["head_dim"])),
            weights.constant(graph, prefix + "attn_k_norm.weight"),
            eps=c["eps"],
            name=prefix + "k_norm",
        ).view((n, c["kv_heads"], c["head_dim"]))
        q = builder.rope(q, cos, sin, interleaved=False, name=prefix + "q_rope")
        k = builder.rope(k, cos, sin, interleaved=False, name=prefix + "k_rope")
        k_attn = k.view((n, c["kv_heads"] * c["head_dim"]))
        v_attn = v.view((n, c["kv_heads"] * c["head_dim"]))
        if real_tokens < n:
            k_attn = builder.slice(k_attn, 0, real_tokens, name=prefix + "attention.k")
            v_attn = builder.slice(v_attn, 0, real_tokens, name=prefix + "attention.v")
        attended = builder.attention(
            q.view((n, c["heads"] * c["head_dim"])),
            k_attn,
            v_attn,
            heads=c["heads"],
            kv_heads=c["kv_heads"],
            name=prefix + "attention",
            causal=True,
            key_rows=real_tokens,
        )
        residual = builder.add(
            residual,
            builder.linear(attended, prefix + "attn_output.weight"),
            name=prefix + "attn_residual",
        )
        normal = builder.rms(
            residual,
            weights.constant(graph, prefix + "ffn_norm.weight"),
            eps=c["eps"],
            name=prefix + "ffn_norm",
        )
        gate = builder.linear(normal, prefix + "ffn_gate.weight")
        up = builder.linear(normal, prefix + "ffn_up.weight")
        activated = builder.swiglu(gate, up, name=prefix + "swiglu")
        residual = builder.add(
            residual,
            builder.linear(activated, prefix + "ffn_down.weight"),
            name=prefix + "ffn_residual",
        )
        if layer + 1 in wanted:
            taps[layer + 1] = _copy_output(graph, residual, f"hidden.{layer + 1}")
    if wanted - taps.keys():
        raise ValueError(f"text taps out of range: {sorted(wanted - taps.keys())}")
    graph.diffusion_sources = (weights, builder.derived)
    return graph, taps


def qwen_tokenizer(weights):
    from akas.text.tokenizer import Tokenizer

    return Tokenizer.from_gguf(weights.gguf.metadata)


def api():
    from types import SimpleNamespace

    return SimpleNamespace(
        rope_tables=rope_tables,
        qwen3vl_rope_tables=qwen3vl_rope_tables,
        copy_output=_copy_output,
        qwen3vl_text_graph=qwen3vl_text_graph,
        qwen_tokenizer=qwen_tokenizer,
    )
