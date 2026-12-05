"""Qwen-Image-2.1 Wan VAE decoder."""

from __future__ import annotations

import numpy as np

from akas.graph import Graph
from akas.models._diffusion.layers import Builder
from akas.models._diffusion.vae import (
    _denormalize,
    _input,
    _rms_nhwc,
    _silu_nhwc,
)
from akas.models._diffusion.weights import ArrayWeights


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

def _wan_upsample(builder, x, prefix, out_channels, *, name, temporal):
    channels = builder.constant(
        name + ".dup_channels", _dup_up_channels(x.shape[-1], out_channels, temporal)
    )
    residual = builder.dup_up(x, channels, name=name + ".shortcut")
    y = builder.upsample(x, name=name + ".resize")
    y = builder.conv(
        y,
        prefix + ".resample.1.weight",
        bias=prefix + ".resample.1.bias",
        padding=1,
        scale=1 / 128,
    )
    return builder.add(residual, y, name=name + ".residual")

_QWEN_VAE_MEAN = np.array([
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
], dtype=np.float32)
_QWEN_VAE_STD = np.array([
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8363, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.4575, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.7358, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
], dtype=np.float32)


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


def _wan_upsample(builder, x, prefix, out_channels, *, name, temporal):
    channels = builder.constant(
        name + ".dup_channels", _dup_up_channels(x.shape[-1], out_channels, temporal)
    )
    residual = builder.dup_up(x, channels, name=name + ".shortcut")
    y = builder.upsample(x, name=name + ".resize")
    y = builder.conv(
        y,
        prefix + ".resample.1.weight",
        bias=prefix + ".resample.1.bias",
        padding=1,
        scale=1 / 128,
    )
    return builder.add(residual, y, name=name + ".residual")



def qwen21_vae_graph(weights, resolution):
    side = resolution // 16
    graph = Graph(contract="reference")
    derived = ArrayWeights()
    b = Builder(graph, weights, derived=derived)
    latent = _input(graph, "latent", (side, side, 64))
    x = _denormalize(
        b, latent, _QWEN_VAE_MEAN, _QWEN_VAE_STD, "qwen.vae.denormalize"
    )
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
    x = _wan_residual(
        b,
        x,
        "decoder.mid_block.resnets.0",
        1152,
        1152,
        name="qwen.vae.mid.0",
    )
    x = _wan_attention(
        b,
        x,
        "decoder.mid_block.attentions.0",
        name="qwen.vae.mid.attention",
        channels=1152,
    )
    x = _wan_residual(
        b,
        x,
        "decoder.mid_block.resnets.1",
        1152,
        1152,
        name="qwen.vae.mid.1",
    )
    channels = 1152
    for level, out_channels in enumerate((1152, 1152, 576, 288, 144)):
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
            channels = out_channels
        if level < 4:
            x = _wan_upsample(
                b,
                x,
                f"decoder.up_blocks.{level}.upsampler",
                out_channels,
                name=f"qwen.vae.up.{level}.upsample",
                temporal=level < 3,
            )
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
    out = b.buffer("image", (resolution, resolution, 4), "float32", role="output")
    graph(
        "copy_buffer",
        dict(n=resolution * resolution * 4, dtype="float32"),
        x.view((resolution * resolution * 4,)),
        out.view((resolution * resolution * 4,)),
    )
    graph.diffusion_sources = (weights, derived)
    return graph


def vae_graph(weights, resolution):
    return qwen21_vae_graph(weights, resolution)
