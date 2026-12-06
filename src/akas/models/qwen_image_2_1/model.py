"""Model composition and request execution."""

from __future__ import annotations

from .weights import (
    denoiser_sources,
    denoiser_weights as make_denoiser_weights,
    text_sources,
    text_weights as make_text_weights,
    vae_sources,
    vae_weights as make_vae_weights,
)

from akas.checkpoints.gguf import GGUF
from akas.graph import Graph
from akas.ops.planning import graph_outputs
from akas.quantization.weights import Weight
from math import prod
from pathlib import Path
import json
import numpy as np


# ---- _denoise_common.py ----
def _denoise_input(graph, name, shape, dtype="float32"):
    return graph.buffer(name, shape, dtype, role="input")


def _time_mlp(builder, weights, prefix, timestep, *, dim, hidden, scale, label):
    graph = builder.graph
    w1 = weights.constant(graph, prefix + ".linear_1.weight")
    b1 = builder.constant("derived.qwen.time.bias1", np.zeros(hidden, dtype=np.float32))
    w2 = weights.constant(graph, prefix + ".linear_2.weight")
    b2 = builder.constant("derived.qwen.time.bias2", np.zeros(hidden, dtype=np.float32))
    out = graph.buffer(prefix + ".time." + label, (hidden,), "float32")
    graph(
        "timestep_embedding",
        dict(dim=dim, hidden=hidden, scale=scale),
        timestep,
        w1,
        b1,
        w2,
        b2,
        out,
    )
    return out.view((1, hidden))


def _split_parts(builder, x, count, width, prefix):
    return [
        builder.split_columns(x, i * width, width, name=f"{prefix}.{i}")
        for i in range(count)
    ]


def _mod_pair(builder, vector, name, *, count=3):
    parts = _split_parts(builder, vector, count, vector.shape[-1] // count, name)
    return parts


def _join_rows(builder, left, right, *, name):
    return builder.concat(left, right, name=name)


# ---- _layers.py ----
class Builder:
    def __init__(self, graph, weights, *, derived=None):
        self.graph = graph
        self.weights = weights
        self.derived = derived

    def constant(self, name, value, *, dtype=None):
        if self.derived is None:
            raise ValueError("derived constants require an ArrayWeights source")
        if dtype is None:
            dtype = "int32" if getattr(value, "dtype", None) == "int32" else "float32"
        self.derived._constants[name] = value
        return self.derived.constant(self.graph, name, dtype=dtype)

    def weight(self, name):
        return self.weights.constant(self.graph, name)

    def buffer(self, name, shape, dtype="float32", *, role="scratch"):
        return self.graph.buffer(name, shape, dtype, role=role)

    def linear(self, x, name, *, bias=None, activation=None, out=None):
        from akas.ops.linear.definition import project

        rows, depth = prod(x.shape[:-1]), x.shape[-1]
        flat = x if len(x.shape) == 2 else x.view((rows, depth))
        weight = self.weights.linear(self.graph, name)
        result = project(
            self.graph,
            flat,
            weight,
            width=depth,
            name=out or (name + ".out"),
        )
        columns = result.shape[-1]
        if bias is not None:
            b = self.weights.constant(self.graph, bias)
            biased = self.graph.buffer(
                (out or (name + ".out")) + ".bias", (rows, columns), "float32"
            )
            self.graph("column_bias", dict(r=rows, c=columns), result, b, biased)
            result = biased
        if activation == "silu":
            activated = self.graph.buffer(
                (out or (name + ".out")) + ".act", (rows, columns), "float32"
            )
            self.graph("silu", dict(r=rows, c=columns), result, activated)
            result = activated
        elif activation in ("gelu", "gelu_tanh"):
            activated = self.graph.buffer(
                (out or (name + ".out")) + ".act", (rows, columns), "float32"
            )
            kind = "gelu_tanh" if activation == "gelu_tanh" else "gelu"
            self.graph(kind, dict(r=rows, c=columns), result, activated)
            result = activated
        elif activation is not None:
            raise ValueError(f"unknown activation {activation}")
        return result if len(x.shape) == 2 else result.view((*x.shape[:-1], columns))

    def rms(self, x, weight, *, eps, name):
        rows, width = x.shape
        flat = x.view((rows * width,))
        w = self.weight(weight) if isinstance(weight, str) else weight
        out = self.graph.buffer(name, (rows * width,), "float32")
        params = dict(r=rows, c=width, eps=eps)
        if getattr(w, "dtype", None) is not None:
            params["weight_dtype"] = w.dtype
        self.graph(
            "rms",
            params,
            flat,
            w,
            out,
        )
        return out.view((rows, width))

    def layer_norm(self, x, *, eps, name, scale=None, bias=None):
        rows, width = x.shape
        w = (
            self.weight(scale)
            if isinstance(scale, str)
            else scale
            if scale is not None
            else self.constant(
                f"derived.ones.{width}", __import__("numpy").ones(width, "float32")
            )
        )
        b = (
            self.weight(bias)
            if isinstance(bias, str)
            else bias
            if bias is not None
            else self.constant(
                f"derived.zeros.{width}", __import__("numpy").zeros(width, "float32")
            )
        )
        out = self.graph.buffer(name, (rows, width), "float32")
        self.graph(
            "affine_layer_norm",
            dict(r=rows, c=width, eps=eps),
            x,
            w,
            b,
            out,
        )
        return out

    def group_norm(self, x, *, groups, eps, name, scale, bias):
        h, w, c = x.shape
        out = self.graph.buffer(name, (h, w, c), "float32")
        self.graph(
            "group_norm",
            dict(h=h, w=w, c=c, groups=groups, eps=eps),
            x,
            self.weight(scale),
            self.weight(bias),
            out,
        )
        return out

    def conv(
        self,
        x,
        name,
        *,
        bias=None,
        stride=1,
        padding=1,
        activation=None,
        scale=1.0,
    ):
        h, w, c = x.shape
        info = self.weights.info(name)
        oc = info.shape[0]
        weight = self.weight(name)
        b = (
            self.weight(bias)
            if bias
            else self.constant(
                f"derived.zeros.{oc}", __import__("numpy").zeros(oc, "float32")
            )
        )
        kh, kw = info.shape[2:]
        oh = (h + 2 * padding - kh) // stride + 1
        ow = (w + 2 * padding - kw) // stride + 1
        out = self.graph.buffer(
            name.replace(".weight", "") + ".conv", (oh, ow, oc), "float32"
        )
        self.graph(
            "conv2d",
            dict(
                h=h,
                w=w,
                c=c,
                oc=oc,
                kh=kh,
                kw=kw,
                stride=stride,
                padding=padding,
                activation=activation or "identity",
                scale=scale,
            ),
            x,
            weight,
            b,
            out,
        )
        return out

    def swiglu(self, gate, up, *, name):
        rows, width = gate.shape
        out = self.graph.buffer(name, (rows, width), "float32")
        self.graph(
            "swiglu",
            dict(r=rows, c=width),
            gate.view((rows * width,)),
            up.view((rows * width,)),
            out.view((rows * width,)),
        )
        return out

    def swiglu_packed(self, packed, *, name):
        rows, double = packed.shape
        width = double // 2
        out = self.graph.buffer(name, (rows, width), "float32")
        self.graph(
            "swiglu",
            dict(r=rows, c=width, packed=True, flat=False),
            packed,
            out,
        )
        return out

    def situ(self, hidden, gate, *, name):
        rows, width = hidden.shape
        out = self.graph.buffer(name, (rows, width), "float32")
        self.graph("situ", dict(r=rows, c=width), hidden, gate, out)
        return out

    def pixel_shuffle(self, x, *, name):
        h, w, c4 = x.shape
        out = self.graph.buffer(name, (h * 2, w * 2, c4 // 4), "float32")
        self.graph(
            "pixel_shuffle",
            dict(h=h, w=w, c=c4 // 4),
            x,
            out,
        )
        return out

    def upsample(self, x, *, name):
        h, w, c = x.shape
        out = self.graph.buffer(name, (h * 2, w * 2, c), "float32")
        self.graph(
            "vision_resize",
            dict(h=h, w=w, c=c, oh=h * 2, ow=w * 2, nearest=True),
            x,
            out,
        )
        return out

    def dup_up(self, x, channels, *, name):
        h, w, c = x.shape
        cout = channels.shape[0]
        out = self.graph.buffer(name, (2 * h, 2 * w, cout), "float32")
        self.graph(
            "dup_up",
            dict(h=h, w=w, cin=c, cout=cout),
            x,
            channels,
            out,
        )
        return out

    def silu(self, x, *, name):
        out = self.graph.buffer(name, x.shape, "float32")
        self.graph("silu", dict(r=x.shape[0], c=x.shape[1]), x, out)
        return out

    def sigmoid_mul(self, x, gate, *, name):
        n = prod(x.shape)
        sigmoid = self.graph.buffer(name + ".sigmoid", x.shape, "float32")
        out = self.graph.buffer(name, x.shape, "float32")
        self.graph(
            "vision_unary",
            dict(n=n, operation="sigmoid"),
            gate.view((n,)),
            sigmoid.view((n,)),
        )
        self.graph(
            "elementwise_binary",
            dict(n=n, operation="multiply"),
            x.view((n,)),
            sigmoid.view((n,)),
            out.view((n,)),
        )
        return out

    def attention(
        self,
        q,
        k,
        v,
        *,
        heads,
        kv_heads,
        name,
        causal=False,
        scale=None,
        key_rows=None,
    ):
        rows = q.shape[0]
        d = q.shape[-1] // heads
        out = self.graph.buffer(name, (rows, heads * d), "float32")
        params = dict(r=rows, h=heads, kh=kv_heads, d=d, causal=causal)
        if key_rows is not None and key_rows != rows:
            params["kr"] = key_rows
        if scale is not None:
            params["scale"] = scale
        self.graph("diffusion_attention", params, q, k, v, out)
        return out

    def rope(self, x, cos, sin, *, interleaved, name):
        r, h, d = x.shape
        out = self.graph.buffer(name, x.shape, "float32")
        self.graph(
            "diffusion_rope",
            dict(
                r=r,
                h=h,
                d=d,
                interleaved=interleaved,
                rotary=cos.shape[-1] * 2,
            ),
            x,
            cos,
            sin,
            out,
        )
        return out

    def modulate(self, x, scale, shift, index, *, name):
        r, c = x.shape
        rows = scale.shape[0]
        out = self.graph.buffer(name, (r, c), "float32")
        self.graph(
            "modulate_indexed",
            dict(r=r, c=c, rows=rows),
            x,
            scale,
            shift,
            index,
            out,
        )
        return out

    def gated_add(self, x, update, gate, index, *, name, tanh_gate=False):
        r, c = x.shape
        rows = gate.shape[0]
        out = self.graph.buffer(name, (r, c), "float32")
        self.graph(
            "gated_add_indexed",
            dict(r=r, c=c, rows=rows, tanh_gate=tanh_gate),
            x,
            update,
            gate,
            index,
            out,
        )
        return out

    def add(self, x, y, *, name):
        n = prod(x.shape)
        out = self.graph.buffer(name, x.shape, "float32")
        self.graph("add", dict(r=n, c=1), x.view((n,)), y.view((n,)), out.view((n,)))
        return out

    def slice(self, x, start, length, *, name=None):
        rows, width = x.shape
        out = self.graph.buffer(name or f"{x.name}.slice", (length, width), "float32")
        self.graph(
            "vision_reindex",
            dict(
                size=rows * width,
                shape=(length, width),
                strides=(width, 1),
                offset=start * width,
            ),
            x.view((rows * width,)),
            out.view((length * width,)),
        )
        return out

    def reindex(self, x, shape, strides, offset=0, *, name=None):
        size = prod(x.shape)
        out = self.graph.buffer(name or f"{x.name}.reindex", (prod(shape),), "float32")
        self.graph(
            "vision_reindex",
            dict(size=size, shape=shape, strides=strides, offset=offset),
            x.view((size,)),
            out,
        )
        return out.view(shape)

    def split_columns(self, x, start, width, *, name=None):
        rows, columns = x.shape
        return self.reindex(
            x,
            (rows, width),
            (columns, 1),
            start,
            name=name or f"{x.name}.cols{start}",
        )

    def concat(self, left, right, *, name):
        rows_l, width = left.shape
        rows_r = right.shape[0]
        out = self.graph.buffer(name, (rows_l + rows_r, width), "float32")
        self.graph(
            "concatenate",
            dict(r=1, left=rows_l * width, right=rows_r * width),
            left.view((rows_l * width,)),
            right.view((rows_r * width,)),
            out.view(((rows_l + rows_r) * width,)),
        )
        return out

    def flatten_tokens(self, x, *, name):
        h, w, c = x.shape
        return x.view((h * w, c))

    def reshape_tokens(self, x, h, w, *, name):
        return x.view((h, w, x.shape[-1]))


# ---- _text_common.py ----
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


# ---- _vae_common.py ----
def _vae_input(graph, name, shape):
    return graph.buffer(name, shape, "float32", role="input")


def _gamma(builder, name):
    value = np.asarray(builder.weights.array(name), dtype=np.float32).reshape(-1)
    return builder.constant("derived.gamma." + name, value)


def _rms_nhwc(builder, x, weight, *, eps, name):
    h, w, c = x.shape
    if isinstance(weight, str):
        weight = _gamma(builder, weight)
    out = builder.rms(x.view((h * w, c)), weight, eps=eps, name=name)
    return out.view((h, w, c))


def _silu_nhwc(builder, x, *, name):
    h, w, c = x.shape
    return builder.silu(x.view((h * w, c)), name=name).view((h, w, c))


def _denormalize(builder, latent, mean, std, name):
    h, w, c = latent.shape
    scale = builder.constant(name + ".scale", std[None, :] - 1)
    shift = builder.constant(name + ".shift", mean[None, :])
    index = builder.constant(name + ".index", np.zeros(h * w, dtype=np.int32))
    return builder.modulate(
        latent.view((h * w, c)),
        scale,
        shift,
        index,
        name=name,
    ).view((h, w, c))


def _image_01(builder, x, *, name="image"):
    """Scale a decoded VAE tensor from [-1, 1] to a clamped image."""
    shape = x.shape
    count = prod(shape)
    scaled = builder.buffer(name + ".scaled", (count,), "float32")
    out = builder.buffer(name, shape, "float32", role="output")
    builder.graph(
        "vision_unary",
        dict(n=count, operation="affine", scale=0.5, offset=0.5),
        x.view((count,)),
        scaled,
    )
    builder.graph(
        "vision_unary",
        dict(n=count, operation="clamp", lo=0.0, hi=1.0),
        scaled,
        out.view((count,)),
    )
    return out


def _resnet(builder, x, prefix, in_channels, out_channels, *, name):
    residual = x
    y = builder.group_norm(
        x,
        groups=32,
        eps=1e-6,
        name=name + ".norm1",
        scale=prefix + ".norm1.weight",
        bias=prefix + ".norm1.bias",
    )
    y = _silu_nhwc(builder, y, name=name + ".silu1")
    y = builder.conv(
        y,
        prefix + ".conv1.weight",
        bias=prefix + ".conv1.bias",
        padding=1,
    )
    y = builder.group_norm(
        y,
        groups=32,
        eps=1e-6,
        name=name + ".norm2",
        scale=prefix + ".norm2.weight",
        bias=prefix + ".norm2.bias",
    )
    y = _silu_nhwc(builder, y, name=name + ".silu2")
    y = builder.conv(
        y,
        prefix + ".conv2.weight",
        bias=prefix + ".conv2.bias",
        padding=1,
    )
    if in_channels != out_channels:
        shortcut = (
            ".nin_shortcut"
            if prefix + ".nin_shortcut.weight" in builder.weights.tensors
            else ".conv_shortcut"
        )
        residual = builder.conv(
            residual,
            prefix + shortcut + ".weight",
            bias=prefix + shortcut + ".bias",
            padding=0,
        )
    return builder.add(residual, y, name=name + ".residual")


def _flux2_attention(builder, x, prefix, *, name, channels, moss):
    h, w, c = x.shape
    norm_prefix = prefix + (".group_norm" if moss else ".norm")
    y = builder.group_norm(
        x,
        groups=32,
        eps=1e-6,
        name=name + ".norm",
        scale=norm_prefix + ".weight",
        bias=norm_prefix + ".bias",
    )
    tokens = y.view((h * w, c))
    if moss:
        q = builder.linear(tokens, prefix + ".to_q.weight", bias=prefix + ".to_q.bias")
        k = builder.linear(tokens, prefix + ".to_k.weight", bias=prefix + ".to_k.bias")
        v = builder.linear(tokens, prefix + ".to_v.weight", bias=prefix + ".to_v.bias")
    else:
        q = builder.conv(
            y,
            prefix + ".q.weight",
            bias=prefix + ".q.bias",
            padding=0,
        ).view((h * w, c))
        k = builder.conv(
            y,
            prefix + ".k.weight",
            bias=prefix + ".k.bias",
            padding=0,
        ).view((h * w, c))
        v = builder.conv(
            y,
            prefix + ".v.weight",
            bias=prefix + ".v.bias",
            padding=0,
        ).view((h * w, c))
    attended = builder.attention(
        q,
        k,
        v,
        heads=1,
        kv_heads=1,
        name=name + ".attention",
    )
    if moss:
        attended = builder.linear(
            attended,
            prefix + ".to_out.0.weight",
            bias=prefix + ".to_out.0.bias",
        )
    else:
        attended = builder.conv(
            attended.view((h, w, c)),
            prefix + ".proj_out.weight",
            bias=prefix + ".proj_out.bias",
            padding=0,
        ).view((h * w, c))
    return builder.add(x, attended.view((h, w, c)), name=name + ".residual")


def _raw_output(builder, x, *, name="raw"):
    """Expose an unscaled decoder tensor for external tiled composition."""
    shape = x.shape
    out = builder.buffer(name, shape, "float32", role="output")
    builder.graph(
        "copy_buffer",
        dict(n=int(prod(shape)), dtype="float32"),
        x.view((int(prod(shape)),)),
        out.view((int(prod(shape)),)),
    )
    return out


# ---- _sampler_common.py ----
def time_snr_shift(alpha, t):
    if alpha == 1.0:
        return t
    return alpha * t / (1 + (alpha - 1) * t)


def discrete_flow_sigmas(steps, shift):
    values = []
    for i in range(steps):
        t = 999.0 - (999.0 / (steps - 1)) * i
        values.append(time_snr_shift(shift, (t + 1) / 1000.0))
    values.append(0.0)
    return np.asarray(values, dtype=np.float32)


def flux_scheduler_sigmas(steps, image_seq_len, *, qwen21):
    if qwen21:
        base_seq, max_seq = 256, 8192
        base_shift, max_shift, terminal = 0.5, 0.9, 0.02
    else:
        base_seq, max_seq = 256, 4096
        base_shift, max_shift, terminal = 0.5, 1.15, 0.0
    m = (max_shift - base_shift) / float(max_seq - base_seq)
    b = base_shift - m * base_seq
    mu = image_seq_len * m + b
    sigmas = []
    for i in range(steps + 1):
        t = 1.0 - i / steps
        if t <= 0:
            sigmas.append(0.0)
        else:
            sigmas.append(float(np.exp(mu) / (np.exp(mu) + (1.0 / t - 1.0))))
    if terminal > 0 and steps > 1:
        scale = (1.0 - sigmas[steps - 1]) / (1.0 - terminal)
        if np.isfinite(scale) and scale > 0:
            for i in range(steps):
                sigmas[i] = 1.0 - (1.0 - sigmas[i]) / scale
    sigmas[steps] = 0.0
    return np.asarray(sigmas, dtype=np.float32)


def flux3_sigmas(steps, shift=6.93):
    values = []
    for i in range(steps + 1):
        u = 1.0 - i / steps
        values.append(shift * u / (1.0 + (shift - 1.0) * u))
    return np.asarray(values, dtype=np.float32)


def philox_randn(n, seed=42):
    """stable-diffusion.cpp's CUDA/Philox normal stream in flat memory order."""
    counter0 = np.full(n, 0, dtype=np.uint32)
    counter1 = np.zeros(n, dtype=np.uint32)
    counter2 = np.arange(n, dtype=np.uint32)
    counter3 = np.zeros(n, dtype=np.uint32)
    key0 = np.uint32(seed & 0xFFFFFFFF)
    key1 = np.uint32((seed >> 32) & 0xFFFFFFFF)
    m0, m1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
    w0, w1 = np.uint32(0x9E3779B9), np.uint32(0xBB67AE85)
    for round_index in range(10):
        v1 = counter0.astype(np.uint64) * m0
        v2 = counter2.astype(np.uint64) * m1
        new0 = ((v2 >> np.uint64(32)).astype(np.uint32)) ^ counter1 ^ key0
        new1 = v2.astype(np.uint32)
        new2 = ((v1 >> np.uint64(32)).astype(np.uint32)) ^ counter3 ^ key1
        new3 = v1.astype(np.uint32)
        counter0, counter1, counter2, counter3 = new0, new1, new2, new3
        if round_index != 9:
            key0 = np.uint32(key0 + w0)
            key1 = np.uint32(key1 + w1)
    two_pow32_inv = np.float32(2.3283064e-10)
    two_pow32_inv_2pi = np.float32(2.3283064e-10 * 6.2831855)
    x = counter0.astype(np.float32)
    y = counter1.astype(np.float32)
    u = x * two_pow32_inv + np.float32(two_pow32_inv / 2)
    v = y * two_pow32_inv_2pi + np.float32(two_pow32_inv_2pi / 2)
    s = np.sqrt(np.float32(-2.0) * np.log(u)).astype(np.float32)
    return (s * np.sin(v)).astype(np.float32)


def _sampler_latent_noise(shape, seed=42):
    """Generate NHWC noise matching stable-diffusion.cpp's flat memory order."""
    h, w, c = shape
    flat = philox_randn(h * w * c, seed)
    return flat.reshape(c, h, w).transpose(1, 2, 0).copy()


def _sampler_euler_step(x, denoised, sigma, sigma_next):
    d = (x - denoised) / sigma
    return x + d * (sigma_next - sigma)


# ---- _weights_common.py ----
def _gguf_raw(gguf, name):
    info = gguf.tensors[name]
    raw = gguf.packed(name)
    if info.type == 0:
        return raw.view("float32")
    if info.type == 1:
        return raw.view("float16")
    return raw


class GGUFWeights:
    """Validated GGUF tensor inventory with graph binding and lazy upload."""

    def __init__(self, path, *, prefix=""):
        self.path = Path(path).resolve()
        self.prefix = prefix
        self.gguf = GGUF(self.path)
        self.tensors = self.gguf.tensors
        self._constants = {}
        self._arrays = {}

    def source_name(self, name):
        return self.prefix + name

    def info(self, name):
        source = self.source_name(name)
        if source not in self.tensors:
            raise KeyError(f"missing diffusion tensor: {source}")
        return self.tensors[source]

    def array(self, name):
        return self.gguf.array(self.source_name(name), dtype=np.float32)

    def constant(self, graph, name, *, dtype="float32"):
        source = self.source_name(name)
        if name not in self._arrays:
            self._arrays[name] = self.gguf.array(source, dtype=np.float32)
        value = self._arrays[name]
        self._constants[name] = value
        if name in graph.buffers:
            return graph.buffer_at(name)
        return graph.buffer(name, value.shape, dtype, role="weight")

    def linear(self, graph, name):
        info = self.info(name)
        source = self.source_name(name)
        if len(info.shape) != 2:
            raise ValueError(f"linear tensor must be a matrix: {name}")
        if name in graph.buffers:
            buf = graph.buffer_at(name)
        else:
            if info.type in (0, 1):
                dtype = "float32" if info.type == 0 else "float16"
                shape = (info.shape[0] * info.shape[1],)
            elif info.type == 30:
                dtype, shape = "uint8", (info.nbytes,)
            else:
                dtype, shape = "uint8", (info.nbytes,)
            buf = graph.buffer(name, shape, dtype, role="weight")
        part = dict(
            rows=info.shape[0],
            format="ggml",
            options={"encoding": info.type},
            row_order=None,
            column_order=None,
        )
        return Weight(tuple(info.shape), (buf,), (part,))

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                if name in self._constants:
                    value = self._constants[name]
                    result[name] = device.from_numpy(np.ascontiguousarray(value))
                    continue
                info = self.tensors[self.source_name(name)]
                raw = np.ascontiguousarray(_gguf_raw(self.gguf, self.source_name(name)))
                result[name] = device.from_numpy(raw)
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


class SafetensorsWeights:
    """FP32 view of an autoencoder's safetensors inventory."""

    def __init__(self, path):
        from akas.checkpoints.safetensors import (
            inspect_float_tensors,
            read_float_tensor,
            tensor_index,
        )

        self.path = Path(path).resolve()
        directory = self.path.parent
        index = tensor_index(directory)
        import json
        import struct

        with self.path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
        self.shapes = {
            name: tuple(info["shape"])
            for name, info in header.items()
            if name != "__metadata__" and info.get("dtype") in ("F32", "F16", "BF16")
        }
        selected = {name: self.shapes[name] for name in index if name in self.shapes}
        self.tensors = inspect_float_tensors(directory, index, selected)
        self._read = read_float_tensor
        self._arrays = {}
        self._constants = {}

    def info(self, name):
        return type("Info", (), {"shape": self.shapes[name]})()

    def array(self, name):
        if name not in self._arrays:
            self._arrays[name] = self._read(self.tensors[name])
        return self._arrays[name]

    def constant(self, graph, name, *, dtype="float32"):
        if name not in graph.buffers:
            value = self.array(name)
            self._constants[name] = value
            return graph.buffer(name, value.shape, dtype, role="weight")
        return graph.buffer_at(name)

    def linear(self, graph, name):
        value = self.array(name)
        if value.ndim == 4 and value.shape[2:] == (1, 1):
            value = value[:, :, 0, 0]
        if value.ndim != 2:
            raise ValueError(f"linear tensor must be a matrix: {name}")
        shape = tuple(value.shape)
        if name not in graph.buffers:
            self._constants[name] = np.ascontiguousarray(value.reshape(-1))
            graph.buffer(name, (value.size,), "float32", role="weight")
        part = dict(
            rows=shape[0],
            format="ggml",
            options={"encoding": 0},
            row_order=None,
            column_order=None,
        )
        return Weight(shape, (graph.buffer_at(name),), (part,))

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                value = self._constants.get(name)
                if value is None:
                    value = self.array(name)
                    if value.ndim == 2:
                        value = value.reshape(-1)
                result[name] = device.from_numpy(np.ascontiguousarray(value))
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


def upload_graph_weights(device, sources, names):
    """Upload each graph weight from its owning source, releasing on failure."""
    owners = {}
    for source in sources:
        for name in getattr(source, "tensors", {}):
            owners[name] = source
        if getattr(source, "prefix", ""):
            for name in getattr(source, "tensors", {}):
                if name.startswith(source.prefix):
                    owners[name[len(source.prefix) :]] = source
        for name in getattr(source, "_constants", {}):
            owners[name] = source
    result = {}
    try:
        for source in sources:
            wanted = [name for name in names if owners.get(name) is source]
            if wanted:
                result.update(source.upload(device, wanted))
        missing = set(names) - result.keys()
        if missing:
            raise KeyError(f"no checkpoint source for weights: {sorted(missing)[:4]}")
        return result
    except BaseException:
        for buffer in result.values():
            buffer.release()
        raise


def weight_names(graph):
    return [
        row["name"]
        for row in graph.metadata()["buffers"]
        if row["role"] == "weight" and not row.get("alias_of")
    ]


class ArrayWeights:
    """Small derived FP32 constants owned by the model, not a checkpoint."""

    def __init__(self, arrays=None):
        self._constants = dict(arrays or {})
        self.tensors = {}

    def constant(self, graph, name, *, dtype="float32"):
        if name not in graph.buffers:
            value = self._constants[name]
            return graph.buffer(name, value.shape, dtype, role="weight")
        return graph.buffer_at(name)

    def upload(self, device, names):
        result = {}
        try:
            for name in names:
                result[name] = device.from_numpy(
                    np.ascontiguousarray(self._constants[name])
                )
            return result
        except BaseException:
            for buffer in result.values():
                buffer.release()
            raise


# ---- _runtime.py ----
def save_derived(directory, graph):
    derived = {}
    for source in getattr(graph, "diffusion_sources", ()):
        if isinstance(source, (ArrayWeights, GGUFWeights)):
            derived.update(source._constants)
    if derived:
        np.savez(Path(directory) / "derived.npz", **derived)


def derived(directory):
    path = Path(directory) / "derived.npz"
    return ArrayWeights(dict(np.load(path))) if path.exists() else ArrayWeights()


def forward_graph(directory):
    from akas.artifacts.read import read_forward
    from akas.graph import Graph

    manifest = read_forward(Path(directory) / "forward.json")
    return Graph.from_metadata(manifest["forward"])


def upload_weights(device, sources, directory):
    return upload_graph_weights(device, sources, weight_names(forward_graph(directory)))


def release_weights(weights):
    for buffer in weights.values():
        buffer.release()


def write_inputs(forward, values, *, reset_state=False):
    from akas.memory.transfer import write_many

    updates = [
        (forward.buffers[name], np.asarray(value))
        for name, value in values.items()
        if name in forward.buffers
    ]
    if reset_state:
        for name, spec in forward.definition.buffers.items():
            if spec.role == "state":
                updates.append(
                    (
                        forward.buffers[name],
                        np.zeros(spec.shape, dtype=spec.dtype),
                    )
                )
    write_many(forward.device, updates)


def outputs(forward):
    return {
        name: forward.buffers[name].to_numpy()
        for name, spec in forward.definition.buffers.items()
        if spec.role == "output"
    }


def run_once(directory, device, weights, values):
    from akas.execution.forward import Forward

    with Forward(directory, device, weights, allocate_io=True) as forward:
        write_inputs(forward, values, reset_state=True)
        forward.run()
        return outputs(forward)


def pad_context(value, length):
    if value.shape[0] == length:
        return value
    padded = np.zeros((length, value.shape[1]), dtype=value.dtype)
    padded[: value.shape[0]] = value
    return padded


def latent_noise(shape, seed):
    generate = _sampler_latent_noise

    return generate(shape, seed)


def euler_step(x, denoised, sigma, sigma_next):
    step = _sampler_euler_step

    return step(x, denoised, sigma, sigma_next)


def write_metadata(directory, **values):
    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / "model.json").write_text(json.dumps(values, indent=2))


def read_metadata(directory):
    return json.loads((Path(directory) / "model.json").read_text())


def save_image(path, image):
    from PIL import Image

    array = np.clip(image, 0.0, 1.0)
    array = (array * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(array).save(path)


def run_vae_parts(bundle, device, source, parts, values, *, output="image"):
    """Execute a partitioned VAE, releasing boundary tensors after last use."""
    arrays = dict(values)
    for part in parts:
        directory = Path(bundle) / part["path"]
        missing = [name for name in part["inputs"] if name not in arrays]
        if missing:
            raise KeyError(f"missing VAE boundary inputs: {missing}")
        weights = upload_weights(device, (source, derived(directory)), directory)
        try:
            result = run_once(
                directory,
                device,
                weights,
                {name: arrays[name] for name in part["inputs"]},
            )
        finally:
            release_weights(weights)
        arrays.update({name: result[name] for name in part["outputs"]})
        for name in part.get("release", ()):
            arrays.pop(name, None)
    return arrays[output]


def _tiling_plan_axis(dimension, tile_size, target_overlap=0.5):
    """Match stable-diffusion.cpp's non-circular VAE tile placement."""
    import math

    if tile_size >= dimension:
        return [(0, 0, 0)]
    extent = dimension - tile_size
    intervals = extent
    if tile_size > 1:
        target = extent / ((1.0 - target_overlap) * tile_size)
        min_intervals = 1 + (extent - 1) // (tile_size - 1)
        max_intervals = max(1, (2 * extent) // tile_size)
        lower = min(max(int(math.floor(target)), min_intervals), max_intervals)
        upper = min(max(int(math.ceil(target)), min_intervals), max_intervals)
        intervals = (
            upper
            if abs(1.0 / upper - 1.0 / target) < abs(1.0 / lower - 1.0 / target)
            else lower
        )
    count = intervals + 1
    positions = [(index * extent) // intervals for index in range(count)]
    plan = []
    for index, offset in enumerate(positions):
        previous = positions[index - 1] if index else -dimension
        next_offset = positions[index + 1] if index + 1 < count else dimension
        before = previous + tile_size - offset if index else 0
        after = offset + tile_size - next_offset if index + 1 < count else 0
        plan.append((offset, before, after))
    return plan


def _tile_axis_weights(size, before, after):
    positions = np.arange(size, dtype=np.float32)
    t = np.ones(size, dtype=np.float32)
    if before:
        mask = positions < before
        t[mask] = positions[mask] / before
    if after:
        mask = positions >= size - after
        t[mask] = (size - positions[mask]) / after
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def run_vae_tiled(bundle, device, source, parts, values, *, output="image"):
    """Decode a large VAE with stable-diffusion.cpp-compatible tiling."""
    from akas.execution.forward import Forward

    latent = np.asarray(values["latent"])
    height, width, _ = latent.shape
    tile_height = min(parts["tile_latent"], height)
    tile_width = min(parts["tile_latent"], width)
    scale = int(parts["scale"])
    directory = Path(bundle) / parts["path"]
    tiles_y = _tiling_plan_axis(height, tile_height, parts.get("overlap", 0.5))
    tiles_x = _tiling_plan_axis(width, tile_width, parts.get("overlap", 0.5))
    result = None
    weights = upload_weights(device, (source, derived(directory)), directory)
    try:
        with Forward(directory, device, weights, allocate_io=True) as forward:
            for y, before_y, after_y in tiles_y:
                for x, before_x, after_x in tiles_x:
                    tile = latent[
                        y : y + tile_height,
                        x : x + tile_width,
                    ]
                    write_inputs(forward, {"latent": tile})
                    forward.run()
                    raw = outputs(forward)["raw"]
                    if result is None:
                        result = np.zeros(
                            (
                                height * scale,
                                width * scale,
                                raw.shape[-1],
                            ),
                            dtype=np.float32,
                        )
                    wy = _tile_axis_weights(
                        tile_height * scale,
                        before_y * scale,
                        after_y * scale,
                    )
                    wx = _tile_axis_weights(
                        tile_width * scale,
                        before_x * scale,
                        after_x * scale,
                    )
                    result[
                        y * scale : (y + tile_height) * scale,
                        x * scale : (x + tile_width) * scale,
                    ] += raw * wy[:, None, None] * wx[None, :, None]
    finally:
        release_weights(weights)
    image = np.clip(result * 0.5 + 0.5, 0.0, 1.0)
    if output != "raw":
        return image
    return result


# ---- _partition.py ----
def _writes(graph, call):
    outputs = graph_outputs(call, contract=graph.contract)
    if outputs is None:
        outputs = call.arguments[-1:] if call.arguments else ()
    return tuple(outputs)


def _owner(graph, name):
    while graph.buffers[name].alias_of is not None:
        name = graph.buffers[name].alias_of
    return name


def _role_buffers(graph, names):
    roots = set()
    for name in names:
        if graph.buffers[name].role != "weight":
            roots.add(_owner(graph, name))
    return roots


def partition_graph(graph, cuts):
    """Return sequential graph parts connected by named storage roots.

    ``cuts`` names activations produced at block boundaries.  Each part's
    metadata dictionary describes the root inputs it needs, the root outputs
    it produces for later parts, and which inputs can be released afterwards.
    """
    producer = {}
    writes = []
    uses = []
    for index, call in enumerate(graph.calls):
        written = _writes(graph, call)
        writes.append(written)
        for name in written:
            producer[_owner(graph, name)] = index
        reads = tuple(call.arguments) + tuple(call.bindings.values())
        uses.append(_role_buffers(graph, reads))

    indexed_cuts = []
    for name in cuts:
        if name not in graph.buffers:
            raise ValueError(f"unknown partition boundary: {name}")
        root = _owner(graph, name)
        if root not in producer:
            raise ValueError(f"partition boundary has no producer: {name}")
        indexed_cuts.append((producer[root], root))
    ends = []
    for index, _ in sorted(set(indexed_cuts)):
        if not ends or index > ends[-1]:
            ends.append(index)
    if not ends or ends[-1] != len(graph.calls) - 1:
        ends.append(len(graph.calls) - 1)

    ranges = []
    start = 0
    for end in ends:
        if start <= end:
            ranges.append((start, end))
            start = end + 1
    if not ranges:
        raise ValueError("cannot partition an empty graph")

    original_outputs = {
        _owner(graph, name)
        for name, spec in graph.buffers.items()
        if spec.role == "output"
    }
    weight_roots = {
        _owner(graph, name)
        for name, spec in graph.buffers.items()
        if spec.role == "weight"
    }
    produced = []
    consumed = []
    for start, end in ranges:
        produced.append(
            {
                _owner(graph, name)
                for index in range(start, end + 1)
                for name in writes[index]
            }
        )
        consumed.append(set().union(*(uses[index] for index in range(start, end + 1))))

    inputs = []
    outputs = []
    for index, (start, end) in enumerate(ranges):
        external = consumed[index] - produced[index] - weight_roots
        future = set(original_outputs)
        for later in range(index + 1, len(ranges)):
            future.update(consumed[later] - produced[later] - weight_roots)
        inputs.append(external)
        outputs.append(produced[index] & future)

    parts = []
    for index, (start, end) in enumerate(ranges):
        part = _subgraph(
            graph,
            start,
            end,
            inputs[index],
            outputs[index],
            weight_roots,
        )
        parts.append(
            {
                "graph": part,
                "inputs": tuple(sorted(inputs[index])),
                "outputs": tuple(sorted(outputs[index])),
            }
        )

    last_use = {
        name: index for index, part in enumerate(parts) for name in part["outputs"]
    }
    for index, part in enumerate(parts):
        for name in part["inputs"]:
            last_use[name] = max(last_use.get(name, index), index)
    for index, part in enumerate(parts):
        release = {name for name in part["inputs"] if last_use[name] == index}
        release.update(
            name
            for name in part["outputs"]
            if last_use.get(name, index) == index and name not in original_outputs
        )
        part["release"] = tuple(sorted(release))
    return parts


def _subgraph(graph, start, end, inputs, outputs, weight_roots):
    needed = set(inputs) | set(outputs)
    for index in range(start, end + 1):
        call = graph.calls[index]
        needed.update(call.arguments)
        needed.update(call.bindings.values())
    # Include the complete alias chain of every view used by the part.
    for name in tuple(needed):
        base = graph.buffers[name].alias_of
        while base is not None:
            needed.add(base)
            base = graph.buffers[base].alias_of

    result = Graph(contract=graph.contract, phase=graph.phase)
    for name, spec in graph.buffers.items():
        if name not in needed:
            continue
        root = _owner(graph, name)
        if root in weight_roots:
            role = "weight"
        elif root in inputs:
            role = "input"
        elif root in outputs:
            role = "output"
        else:
            role = "scratch"
        result.buffer(
            name,
            spec.shape,
            spec.dtype,
            role=role,
            alias_of=spec.alias_of,
        )
    for index in range(start, end + 1):
        call = graph.calls[index]
        result(
            call.kind,
            call.parameters,
            *call.arguments,
            label=call.label,
            **call.bindings,
        )
    result.diffusion_sources = getattr(graph, "diffusion_sources", ())
    result.diffusion_cuts = ()
    return result


def compile_vae(graph, out, *, provider="cuda", target="sm_89", search=False, split):
    """Compile a full VAE or memory-bounded parts and return part metadata."""
    from pathlib import Path

    from akas.compilation.compile import produce

    out = Path(out)
    if not split:
        produce(graph, out / "vae", provider=provider, target=target, search=search)
        save_derived(out / "vae", graph)
        return None
    parts = []
    for index, part in enumerate(partition_graph(graph, graph.diffusion_cuts)):
        directory = out / "vae_parts" / f"vae_part_{index:02d}"
        produce(
            part["graph"],
            directory,
            provider=provider,
            target=target,
            search=search,
        )
        save_derived(directory, part["graph"])
        parts.append(
            {
                "path": str(directory.relative_to(out)),
                "inputs": list(part["inputs"]),
                "outputs": list(part["outputs"]),
                "release": list(part["release"]),
            }
        )
    return parts


# ---- _flux2_norm.py ----
FLUX2_MEAN = np.array(
    [
        -0.0676,
        -0.0715,
        -0.0753,
        -0.0745,
        0.0223,
        0.018,
        0.0142,
        0.0184,
        -0.0001,
        -0.0063,
        -0.0002,
        -0.0031,
        -0.0272,
        -0.0281,
        -0.0276,
        -0.029,
        -0.0769,
        -0.0672,
        -0.0902,
        -0.0892,
        0.0168,
        0.0152,
        0.0079,
        0.0086,
        0.0083,
        0.0015,
        0.0003,
        -0.0043,
        -0.0439,
        -0.0419,
        -0.0438,
        -0.0431,
        -0.0102,
        -0.0132,
        -0.0066,
        -0.0048,
        -0.0311,
        -0.0306,
        -0.0279,
        -0.018,
        0.003,
        0.0015,
        0.0126,
        0.0145,
        0.0347,
        0.0338,
        0.0337,
        0.0283,
        0.002,
        0.0047,
        0.0047,
        0.005,
        0.0123,
        0.0081,
        0.0081,
        0.0146,
        0.0681,
        0.0679,
        0.0767,
        0.0732,
        -0.0462,
        -0.0474,
        -0.0392,
        -0.0511,
        -0.0528,
        -0.0477,
        -0.047,
        -0.0517,
        -0.0317,
        -0.0316,
        -0.0345,
        -0.0283,
        0.051,
        0.0445,
        0.0578,
        0.0458,
        -0.0412,
        -0.0458,
        -0.0487,
        -0.0467,
        -0.0088,
        -0.0106,
        -0.0088,
        -0.0046,
        -0.0376,
        -0.0432,
        -0.0436,
        -0.0499,
        0.0118,
        0.0166,
        0.0203,
        0.0279,
        0.0113,
        0.0129,
        0.0016,
        0.0072,
        -0.0118,
        -0.0018,
        -0.0141,
        -0.0054,
        -0.0091,
        -0.0138,
        -0.0145,
        -0.0187,
        0.0323,
        0.0305,
        0.0259,
        0.03,
        0.054,
        0.0614,
        0.0495,
        0.059,
        -0.0511,
        -0.0603,
        -0.0478,
        -0.0524,
        -0.0227,
        -0.0274,
        -0.0154,
        -0.0255,
        -0.0572,
        -0.0565,
        -0.0518,
        -0.0496,
        0.0116,
        0.0054,
        0.0163,
        0.0104,
    ],
    dtype=np.float32,
)
FLUX2_STD = np.array(
    [
        1.8029,
        1.7786,
        1.7868,
        1.7837,
        1.7717,
        1.759,
        1.761,
        1.7479,
        1.7336,
        1.7373,
        1.734,
        1.7343,
        1.8626,
        1.8527,
        1.8629,
        1.8589,
        1.7593,
        1.7526,
        1.7556,
        1.7583,
        1.7363,
        1.74,
        1.7355,
        1.7394,
        1.7342,
        1.7246,
        1.7392,
        1.7304,
        1.7551,
        1.7513,
        1.7559,
        1.7488,
        1.8449,
        1.8454,
        1.855,
        1.8535,
        1.824,
        1.7813,
        1.7854,
        1.7945,
        1.8047,
        1.7876,
        1.7695,
        1.7676,
        1.7782,
        1.7667,
        1.7925,
        1.7848,
        1.7579,
        1.7407,
        1.7483,
        1.7368,
        1.7961,
        1.7998,
        1.792,
        1.7925,
        1.778,
        1.7747,
        1.7727,
        1.7749,
        1.7526,
        1.7447,
        1.7657,
        1.7495,
        1.7775,
        1.772,
        1.7813,
        1.7813,
        1.8162,
        1.8013,
        1.8023,
        1.8033,
        1.7527,
        1.7331,
        1.7563,
        1.7482,
        1.761,
        1.7507,
        1.7681,
        1.7613,
        1.7665,
        1.7545,
        1.7828,
        1.7726,
        1.7896,
        1.7999,
        1.7864,
        1.776,
        1.7613,
        1.7625,
        1.756,
        1.7577,
        1.7783,
        1.7671,
        1.781,
        1.7799,
        1.7201,
        1.7068,
        1.7265,
        1.7091,
        1.7793,
        1.7578,
        1.7502,
        1.7455,
        1.7587,
        1.75,
        1.7525,
        1.7362,
        1.7616,
        1.7572,
        1.7444,
        1.743,
        1.7509,
        1.761,
        1.7634,
        1.7612,
        1.7254,
        1.7135,
        1.7321,
        1.7226,
        1.7664,
        1.7624,
        1.7718,
        1.7664,
        1.7457,
        1.7441,
        1.7569,
        1.753,
    ],
    dtype=np.float32,
)


# ---- _denoiser.py ----


def qwen21_graph(weights, resolution, context_length):
    side = resolution // 16
    image_tokens, text_tokens = side * side, context_length
    total = image_tokens + text_tokens
    graph = Graph(contract="reference")
    derived = ArrayWeights()
    b = Builder(graph, weights, derived=derived)
    latent = _denoise_input(graph, "latent", (image_tokens, 64))
    context = _denoise_input(graph, "context", (text_tokens, 4096))
    timestep = _denoise_input(graph, "timestep", (1,))
    zero_timestep = _denoise_input(graph, "zero_timestep", (1,))
    index = _denoise_input(graph, "mod_index", (total,), "int32")
    time = _time_mlp(
        b,
        weights,
        "time_text_embed.timestep_embedder",
        timestep,
        dim=256,
        hidden=4096,
        scale=1.0,
        label="target",
    )
    zero = _time_mlp(
        b,
        weights,
        "time_text_embed.timestep_embedder",
        zero_timestep,
        dim=256,
        hidden=4096,
        scale=1.0,
        label="zero",
    )
    time_rows = b.concat(time, zero, name="qwen.time_rows")
    time_mod = b.silu(time_rows, name="qwen.time_mod")
    base_mod = b.linear(time_mod, "modulation.1.weight")
    base_mod = _split_parts(b, base_mod, 4, 4096, "qwen.base_mod")
    text_norm_weight = weights.array("txt_in.text_norm.weight") + 1.0
    text_norm_weight = b.constant("qwen.text_norm.weight", text_norm_weight)
    text = b.rms(
        context,
        text_norm_weight,
        eps=1e-6,
        name="qwen.text_norm",
    )
    text = b.linear(text, "txt_in.in_layer.weight", activation="gelu")
    text = b.linear(text, "txt_in.out_layer.weight")
    image = b.linear(latent, "img_in.weight")
    joint = b.concat(text, image, name="qwen.joint")
    text_positions = np.array([[i, i, i] for i in range(text_tokens)], dtype=np.float32)
    image_positions = np.array(
        [
            [text_tokens, y - side // 2, x - side // 2]
            for y in range(side)
            for x in range(side)
        ],
        dtype=np.float32,
    )
    joint_positions = np.concatenate((text_positions, image_positions), axis=0)
    cos, sin = rope_tables(joint_positions, [16, 56, 56], 10000.0, interleaved=True)
    cos = b.constant("qwen.joint.cos", cos)
    sin = b.constant("qwen.joint.sin", sin)
    for i in range(32):
        prefix = f"transformer_blocks.{i}"
        mod = base_mod
        h = b.layer_norm(joint, eps=1e-6, name=f"{prefix}.norm1")
        h = b.modulate(
            h,
            mod[0],
            b.constant(
                "derived.qwen.zero_shift",
                np.zeros((2, 4096), dtype=np.float32),
            ),
            index,
            name=f"{prefix}.modulate1",
        )
        q = b.linear(h, f"{prefix}.attn.to_q.weight")
        k = b.linear(h, f"{prefix}.attn.to_k.weight")
        v = b.linear(h, f"{prefix}.attn.to_v.weight")
        q = b.rms(
            q.view((q.shape[0] * 32, 128)),
            weights.constant(graph, f"{prefix}.attn.norm_q.weight"),
            eps=1e-6,
            name=f"{prefix}.qnorm",
        ).view((q.shape[0], 32, 128))
        k = b.rms(
            k.view((k.shape[0] * 32, 128)),
            weights.constant(graph, f"{prefix}.attn.norm_k.weight"),
            eps=1e-6,
            name=f"{prefix}.knorm",
        ).view((q.shape[0], 32, 128))
        q = b.rope(
            q,
            cos,
            sin,
            interleaved=True,
            name=f"{prefix}.qrope",
        )
        k = b.rope(
            k,
            cos,
            sin,
            interleaved=True,
            name=f"{prefix}.krope",
        )
        q = q.view((q.shape[0], 4096))
        k = k.view((k.shape[0], 4096))
        q_text = b.slice(q, 0, text_tokens, name=f"{prefix}.q_text")
        k_text = b.slice(k, 0, text_tokens, name=f"{prefix}.k_text")
        v_text = b.slice(v, 0, text_tokens, name=f"{prefix}.v_text")
        attended_text = b.attention(
            q_text,
            k_text,
            v_text,
            heads=32,
            kv_heads=32,
            name=f"{prefix}.text_attention",
            causal=True,
        )
        q_image = b.slice(q, text_tokens, image_tokens, name=f"{prefix}.q_image")
        attended_image = b.attention(
            q_image,
            k,
            v,
            heads=32,
            kv_heads=32,
            name=f"{prefix}.image_attention",
            key_rows=total,
        )
        attended = b.concat(attended_text, attended_image, name=f"{prefix}.attention")
        attended = b.linear(attended, f"{prefix}.attn.to_out.0.weight")
        joint = b.gated_add(
            joint,
            attended,
            mod[1],
            index,
            name=f"{prefix}.attn_gate",
            tanh_gate=True,
        )
        h = b.layer_norm(joint, eps=1e-6, name=f"{prefix}.norm2")
        h = b.modulate(
            h,
            mod[2],
            b.constant(
                "derived.qwen.zero_shift",
                np.zeros((2, 4096), dtype=np.float32),
            ),
            index,
            name=f"{prefix}.modulate2",
        )
        h = b.linear(h, f"{prefix}.img_mlp.gate_up.weight")
        h = b.swiglu_packed(h, name=f"{prefix}.swiglu")
        h = b.linear(h, f"{prefix}.img_mlp.out.weight")
        joint = b.gated_add(
            joint,
            h,
            mod[3],
            index,
            name=f"{prefix}.ffn_gate",
            tanh_gate=True,
        )
    image = b.slice(joint, text_tokens, image_tokens, name="qwen.image_out")
    final_time = b.slice(time_mod, 0, 1, name="qwen.final_time")
    final_scale = b.linear(final_time, "norm_out.linear.weight")
    image = b.layer_norm(image, eps=1e-6, name="qwen.final.norm")
    image = b.modulate(
        image,
        final_scale,
        b.constant("derived.qwen.final_zero_shift", np.zeros((1, 4096), np.float32)),
        b.constant("derived.qwen.image_index", np.zeros(image_tokens, dtype=np.int32)),
        name="qwen.final.mod",
    )
    graph.diffusion_sources = (weights, derived)
    return graph, b.linear(image, "proj_out.weight")


def denoiser_graph(weights, resolution, context_length):
    return qwen21_graph(weights, resolution, context_length)


# ---- _text.py ----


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


# ---- _vae.py ----


_QWEN_VAE_MEAN = np.array(
    [
        0.5126,
        0.7721,
        -0.0631,
        1.3506,
        -0.7855,
        -2.1025,
        -0.3458,
        1.3722,
        1.8873,
        -1.7177,
        -0.6510,
        0.2732,
        0.7562,
        -0.6163,
        -1.0277,
        3.8363,
        2.0210,
        0.0472,
        0.9320,
        2.0087,
        2.4954,
        -0.1391,
        -1.4249,
        1.8464,
        -0.5236,
        1.2826,
        3.7046,
        -1.3035,
        2.7286,
        -1.4518,
        -1.9036,
        -1.9955,
        -0.0342,
        -1.0265,
        -0.7636,
        3.0555,
        0.0746,
        -3.0751,
        -0.1076,
        1.7376,
        -1.0914,
        -1.9435,
        -0.2784,
        -1.3680,
        0.4809,
        -0.4433,
        0.3764,
        0.5729,
        -2.0595,
        1.0960,
        -1.3260,
        -2.0211,
        -5.0179,
        0.5275,
        4.0162,
        1.8505,
        0.3026,
        1.9373,
        1.4937,
        0.2632,
        0.5547,
        -1.7121,
        -0.1562,
        0.0304,
    ],
    dtype=np.float32,
)
_QWEN_VAE_STD = np.array(
    [
        3.2001,
        3.2936,
        3.4321,
        3.0091,
        3.1061,
        4.0379,
        4.0705,
        3.7910,
        3.0785,
        3.6500,
        3.9308,
        3.0904,
        2.8778,
        3.7675,
        3.7320,
        5.0756,
        3.2864,
        4.0397,
        3.1317,
        4.0443,
        2.9249,
        3.9454,
        3.0988,
        4.2489,
        3.4896,
        3.8513,
        3.9323,
        3.4719,
        3.7498,
        4.2830,
        3.5694,
        4.2467,
        3.9037,
        3.2947,
        5.0770,
        3.5075,
        3.2700,
        3.4767,
        2.8063,
        5.1125,
        3.5327,
        4.7833,
        3.1286,
        4.1819,
        3.8527,
        3.8312,
        3.5605,
        4.3875,
        3.9624,
        4.0168,
        3.5643,
        4.0550,
        5.5614,
        4.2963,
        4.4080,
        3.4959,
        3.8747,
        3.7608,
        3.5735,
        3.1490,
        3.7662,
        3.6746,
        3.4563,
        3.8161,
    ],
    dtype=np.float32,
)


def _wan_residual(builder, x, prefix, in_channels, out_channels, *, name):
    residual = x
    y = _rms_nhwc(
        builder,
        x,
        prefix + ".norm1.gamma",
        eps=1e-12,
        name=name + ".norm1",
    )
    y = _silu_nhwc(builder, y, name=name + ".silu1")
    y = builder.conv(
        y,
        prefix + ".conv1.weight",
        bias=prefix + ".conv1.bias",
        padding=1,
        scale=1 / 128,
    )
    y = _rms_nhwc(
        builder,
        y,
        prefix + ".norm2.gamma",
        eps=1e-12,
        name=name + ".norm2",
    )
    y = _silu_nhwc(builder, y, name=name + ".silu2")
    y = builder.conv(
        y,
        prefix + ".conv2.weight",
        bias=prefix + ".conv2.bias",
        padding=1,
        scale=1 / 128,
    )
    if in_channels != out_channels:
        residual = builder.conv(
            residual,
            prefix + ".conv_shortcut.weight",
            bias=prefix + ".conv_shortcut.bias",
            padding=0,
            scale=1 / 128,
        )
    return builder.add(residual, y, name=name + ".residual")


def _wan_attention(builder, x, prefix, *, name, channels):
    h, w, c = x.shape
    y = _rms_nhwc(
        builder,
        x,
        prefix + ".norm.gamma",
        eps=1e-12,
        name=name + ".norm",
    )
    qkv = builder.conv(
        y,
        prefix + ".to_qkv.weight",
        bias=prefix + ".to_qkv.bias",
        padding=0,
        scale=1 / 128,
    ).view((h * w, 3 * c))
    q = builder.split_columns(qkv, 0, c)
    k = builder.split_columns(qkv, c, c)
    v = builder.split_columns(qkv, 2 * c, c)
    attended = builder.attention(
        q,
        k,
        v,
        heads=1,
        kv_heads=1,
        name=name + ".attention",
    )
    attended = builder.conv(
        attended.view((h, w, c)),
        prefix + ".proj.weight",
        bias=prefix + ".proj.bias",
        padding=0,
        scale=1 / 128,
    )
    return builder.add(x, attended, name=name + ".residual")


def _dup_up_channels(cin, cout, temporal):
    """Reproduce Wan's DupUp3D channel mapping for a single frame."""
    h = w = 4
    factor_t = 2 if temporal else 1
    repeats = cout * factor_t * 4 // cin
    if repeats * cin != cout * factor_t * 4:
        raise ValueError("DupUp3D channel geometry is not integral")
    x = np.arange(cin * h * w, dtype=np.int64).reshape(cin, 1, h, w)

    def reshape(value, ne):
        return value.reshape((ne[3], ne[2], ne[1], ne[0]), order="C")

    def permute(value, axes):
        ne = [value.shape[3], value.shape[2], value.shape[1], value.shape[0]]
        strides = [
            value.strides[3],
            value.strides[2],
            value.strides[1],
            value.strides[0],
        ]
        new_ne = [ne[axis] for axis in axes]
        new_strides = [strides[axis] for axis in axes]
        return np.lib.stride_tricks.as_strided(
            value,
            shape=(new_ne[3], new_ne[2], new_ne[1], new_ne[0]),
            strides=(
                new_strides[3],
                new_strides[2],
                new_strides[1],
                new_strides[0],
            ),
        ).copy()

    source = x
    for _ in range(1, repeats):
        x = np.concatenate((x, source), axis=1)
    x = reshape(x, (w, h, 2, 2 * factor_t * cout))
    x = permute(x, (2, 0, 1, 3))
    x = reshape(x, (2 * w, h, 2, factor_t * cout))
    x = permute(x, (0, 2, 1, 3))
    x = reshape(x, (2 * w * 2 * h, 1, factor_t, cout))
    x = permute(x, (0, 2, 1, 3))
    x = reshape(x, (2 * w, 2 * h, factor_t, cout))
    x = x[:, factor_t - 1 : factor_t]
    mapped = x[:, 0].transpose(1, 2, 0)
    table = np.empty((cout, 4), dtype=np.int32)
    for channel in range(cout):
        for phase in range(4):
            py, px = divmod(phase, 2)
            values = mapped[py::2, px::2, channel]
            source_channels = values // (h * w)
            if not np.all(source_channels == source_channels.flat[0]):
                raise ValueError("unexpected DupUp3D channel layout")
            table[channel, phase] = source_channels.flat[0]
            expected = (
                source_channels.flat[0] * h * w
                + (np.arange(py, 2 * h, 2)[:, None] // 2) * w
                + np.arange(px, 2 * w, 2)[None, :] // 2
            )
            if not np.array_equal(values, expected):
                raise ValueError("unexpected DupUp3D spatial layout")
    return table


def _wan_upsample(builder, x, shortcut, prefix, out_channels, *, name, temporal):
    channels = builder.constant(
        name + ".dup_channels",
        _dup_up_channels(shortcut.shape[-1], out_channels, temporal),
    )
    residual = builder.dup_up(shortcut, channels, name=name + ".shortcut")
    y = builder.upsample(x, name=name + ".resize")
    y = builder.conv(
        y,
        prefix + ".resample.1.weight",
        bias=prefix + ".resample.1.bias",
        padding=1,
        scale=1 / 128,
    )
    return builder.add(residual, y, name=name + ".residual")


def qwen21_vae_graph(weights, resolution, *, raw=False):
    side = resolution // 16
    graph = Graph(contract="reference")
    derived = ArrayWeights()
    b = Builder(graph, weights, derived=derived)
    latent = _vae_input(graph, "latent", (side, side, 64))
    x = _denormalize(b, latent, _QWEN_VAE_MEAN, _QWEN_VAE_STD, "qwen.vae.denormalize")
    x = b.conv(
        x,
        "post_quant_conv.weight",
        bias="post_quant_conv.bias",
        padding=0,
        scale=1 / 128,
    )
    x = b.conv(
        x,
        "decoder.conv_in.weight",
        bias="decoder.conv_in.bias",
        padding=1,
        scale=1 / 128,
    )
    cuts = []
    x = _wan_residual(
        b,
        x,
        "decoder.mid_block.resnets.0",
        1152,
        1152,
        name="qwen.vae.mid.0",
    )
    cuts.append(x.name)
    x = _wan_attention(
        b,
        x,
        "decoder.mid_block.attentions.0",
        name="qwen.vae.mid.attention",
        channels=1152,
    )
    cuts.append(x.name)
    x = _wan_residual(
        b,
        x,
        "decoder.mid_block.resnets.1",
        1152,
        1152,
        name="qwen.vae.mid.1",
    )
    cuts.append(x.name)
    channels = 1152
    for level, out_channels in enumerate((1152, 1152, 576, 288, 144)):
        level_vae_input = x
        for j in range(3):
            prefix = f"decoder.up_blocks.{level}.resnets.{j}"
            x = _wan_residual(
                b,
                x,
                prefix,
                channels,
                out_channels,
                name=f"qwen.vae.up.{level}.{j}",
            )
            cuts.append(x.name)
            channels = out_channels
        if level < 4:
            x = _wan_upsample(
                b,
                x,
                level_vae_input,
                f"decoder.up_blocks.{level}.upsampler",
                out_channels,
                name=f"qwen.vae.up.{level}.upsample",
                temporal=level < 3,
            )
            cuts.append(x.name)
    x = _rms_nhwc(
        b,
        x,
        "decoder.norm_out.gamma",
        eps=1e-12,
        name="qwen.vae.norm_out",
    )
    x = _silu_nhwc(b, x, name="qwen.vae.final_silu")
    x = b.conv(
        x,
        "decoder.conv_out.weight",
        bias="decoder.conv_out.bias",
        padding=1,
        scale=1 / 128,
    )
    if raw:
        _raw_output(b, x)
    else:
        _image_01(b, x)
    graph.diffusion_sources = (weights, derived)
    graph.diffusion_cuts = tuple(cuts)
    return graph


def vae_graph(weights, resolution, *, raw=False):
    return qwen21_vae_graph(weights, resolution, raw=raw)


# ---- _sampler.py ----
def sigmas(steps, image_seq_len):
    base_seq, max_seq = 256, 8192
    base_shift, max_shift, terminal = 0.5, 0.9, 0.02
    m = (max_shift - base_shift) / float(max_seq - base_seq)
    b = base_shift - m * base_seq
    mu = image_seq_len * m + b
    values = []
    for i in range(steps + 1):
        t = 1.0 - i / steps
        if t <= 0:
            values.append(0.0)
        else:
            values.append(float(np.exp(mu) / (np.exp(mu) + (1.0 / t - 1.0))))
    if steps > 1:
        scale = (1.0 - values[steps - 1]) / (1.0 - terminal)
        if np.isfinite(scale) and scale > 0:
            for i in range(steps):
                values[i] = 1.0 - (1.0 - values[i]) / scale
    values[steps] = 0.0
    return np.asarray(values, dtype=np.float32)


# ---- request implementation aliases ----


def _text_sources(spec, directory):
    return text_sources(spec, directory)


def _compile_branch(weights, resolution, context, out, search):
    from akas.compilation.compile import produce

    graph, output = denoiser_graph(weights, resolution, context)
    graph.replace_buffer(output.name, role="output")
    produce(
        graph,
        out,
        provider="cuda",
        target="sm_89",
        search=search,
    )
    save_derived(out, graph)
    return output.name


def compile_model(spec, resolution, request, out, *, search=False):
    from akas.compilation.compile import produce

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text_source = make_text_weights(spec)
    positive_ids, positive_prefix = tokenize(text_source, request.prompt)
    negative_ids, negative_prefix = tokenize(text_source, request.negative)
    positive_context = context_length(len(positive_ids), positive_prefix)
    negative_context = context_length(len(negative_ids), negative_prefix)
    for name, ids in (("text", positive_ids), ("text_negative", negative_ids)):
        graph, _ = text_graph(text_source, ids)
        produce(
            graph,
            out / name,
            provider="cuda",
            target="sm_89",
            search=search,
        )
        save_derived(out / name, graph)
    denoiser_source = make_denoiser_weights(spec)
    positive_output = _compile_branch(
        denoiser_source, resolution, positive_context, out / "denoiser", search
    )
    negative_output = _compile_branch(
        denoiser_source,
        resolution,
        negative_context,
        out / "denoiser_negative",
        search,
    )
    tiled_vae = resolution >= 2048
    vae = vae_graph(
        make_vae_weights(spec),
        1024 if tiled_vae else resolution,
        raw=tiled_vae,
    )
    vae_parts = compile_vae(vae, out, search=search, split=False)
    vae_tile = (
        {
            "path": "vae",
            "tile_latent": 1024 // 16,
            "scale": 16,
            "overlap": 0.5,
        }
        if tiled_vae
        else None
    )
    write_metadata(
        out,
        id=spec.id,
        resolution=resolution,
        positive_context=positive_context,
        negative_context=negative_context,
        positive_prefix=positive_prefix,
        negative_prefix=negative_prefix,
        vae_parts=vae_parts,
        vae_tile=vae_tile,
        positive_output=positive_output,
        negative_output=negative_output,
        steps=request.steps,
        cfg=request.cfg,
        seed=request.seed,
    )


def _run_text(spec, directory, ids, prefix, device):
    sources = _text_sources(spec, directory)
    weights = upload_weights(device, sources, directory)
    try:
        encoded = run_once(
            directory,
            device,
            weights,
            {
                "tokens": np.asarray(ids, dtype=np.int32),
                "flat_positions": np.arange(len(ids), dtype=np.int32),
                "lengths": np.asarray([len(ids)], dtype=np.int32),
            },
        )
        return {name: value[prefix:] for name, value in encoded.items()}
    finally:
        release_weights(weights)


def _index(resolution, tokens):
    image = (resolution // 16) ** 2
    return np.concatenate(
        (np.ones(tokens, dtype=np.int32), np.zeros(image, dtype=np.int32))
    )


def generate(spec, bundle, request, *, device):
    from akas.execution.forward import Forward

    metadata = read_metadata(bundle)
    resolution = metadata["resolution"]
    text_source = make_text_weights(spec)
    positive_ids, positive_prefix = tokenize(text_source, request.prompt)
    negative_ids, negative_prefix = tokenize(text_source, request.negative)
    positive = _run_text(spec, bundle / "text", positive_ids, positive_prefix, device)
    negative = _run_text(
        spec, bundle / "text_negative", negative_ids, negative_prefix, device
    )
    context = pad_context(positive["hidden.36"], metadata["positive_context"])
    negative_context = pad_context(negative["hidden.36"], metadata["negative_context"])
    weights = upload_weights(
        device,
        denoiser_sources(spec, bundle / "denoiser"),
        bundle / "denoiser",
    )
    negative_weights = upload_weights(
        device,
        denoiser_sources(spec, bundle / "denoiser_negative"),
        bundle / "denoiser_negative",
    )
    latent = latent_noise(
        (resolution // 16, resolution // 16, 64), request.seed
    ).reshape((-1, 64))
    schedule = sigmas(request.steps, (resolution // 16) ** 2)
    latent = latent * schedule[0]
    try:
        with (
            Forward(
                bundle / "denoiser", device, weights, allocate_io=True
            ) as positive_forward,
            Forward(
                bundle / "denoiser_negative",
                device,
                negative_weights,
                allocate_io=True,
            ) as negative_forward,
        ):
            for i in range(len(schedule) - 1):
                sigma, sigma_next = float(schedule[i]), float(schedule[i + 1])
                if sigma == sigma_next:
                    continue
                timestep = sigma * 1000.0
                write_inputs(
                    positive_forward,
                    {
                        "latent": latent,
                        "context": context,
                        "timestep": np.asarray([timestep], dtype=np.float32),
                        "zero_timestep": np.zeros(1, dtype=np.float32),
                        "mod_index": _index(resolution, metadata["positive_context"]),
                    },
                )
                positive_forward.run()
                velocity = outputs(positive_forward)[metadata["positive_output"]]
                write_inputs(
                    negative_forward,
                    {
                        "latent": latent,
                        "context": negative_context,
                        "timestep": np.asarray([timestep], dtype=np.float32),
                        "zero_timestep": np.zeros(1, dtype=np.float32),
                        "mod_index": _index(resolution, metadata["negative_context"]),
                    },
                )
                negative_forward.run()
                negative_velocity = outputs(negative_forward)[
                    metadata["negative_output"]
                ]
                velocity = negative_velocity + request.cfg * (
                    velocity - negative_velocity
                )
                denoised = latent - sigma * velocity
                latent = euler_step(latent, denoised, sigma, sigma_next)
    finally:
        release_weights(weights)
        release_weights(negative_weights)
    if metadata.get("vae_tile"):
        return run_vae_tiled(
            bundle,
            device,
            make_vae_weights(spec),
            metadata["vae_tile"],
            {"latent": latent.reshape((resolution // 16, resolution // 16, 64))},
        )
    if metadata.get("vae_parts"):
        return run_vae_parts(
            bundle,
            device,
            make_vae_weights(spec),
            metadata["vae_parts"],
            {"latent": latent.reshape((resolution // 16, resolution // 16, 64))},
        )
    vae_source = upload_weights(
        device, vae_sources(spec, bundle / "vae"), bundle / "vae"
    )
    try:
        return run_once(
            bundle / "vae",
            device,
            vae_source,
            {"latent": latent.reshape((resolution // 16, resolution // 16, 64))},
        )["image"]
    finally:
        release_weights(vae_source)
