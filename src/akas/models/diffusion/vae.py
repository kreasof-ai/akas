"""Shared autoencoder graph primitives."""

from __future__ import annotations

from math import prod

import numpy as np


def _input(graph, name, shape):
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


def api():
    from types import SimpleNamespace

    from akas.models.diffusion._flux2_norm import FLUX2_MEAN, FLUX2_STD

    return SimpleNamespace(
        input=_input,
        gamma=_gamma,
        rms_nhwc=_rms_nhwc,
        silu_nhwc=_silu_nhwc,
        denormalize=_denormalize,
        image_01=_image_01,
        resnet=_resnet,
        flux2_attention=_flux2_attention,
        raw_output=_raw_output,
        flux2_mean=FLUX2_MEAN,
        flux2_std=FLUX2_STD,
    )
