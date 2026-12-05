"""FLUX.2 autoencoder decoder for MOSS-Image-SFT."""

from __future__ import annotations

from akas.graph import Graph
from akas.models._diffusion._flux2_norm import FLUX2_MEAN, FLUX2_STD
from akas.models._diffusion.vae import (
    _denormalize,
    _flux2_attention,
    _input,
    _resnet,
    _silu_nhwc,
)
from akas.models._diffusion.layers import Builder
from akas.models._diffusion.weights import ArrayWeights


def vae_graph(weights, resolution):
    side = resolution // 16
    graph = Graph(contract="reference")
    b = Builder(graph, weights, derived=ArrayWeights())
    latent = _input(graph, "latent", (side, side, 128))
    x = _denormalize(b, latent, FLUX2_MEAN, FLUX2_STD, "vae.denormalize")
    x = b.pixel_shuffle(x, name="vae.pixel_shuffle")
    x = b.conv(
        x,
        "post_quant_conv.weight",
        bias="post_quant_conv.bias",
        padding=0,
    )
    x = b.conv(
        x,
        "decoder.conv_in.weight",
        bias="decoder.conv_in.bias",
        padding=1,
    )
    ch = weights.info("decoder.conv_in.weight").shape[0] // 4
    x = _resnet(
        b,
        x,
        "decoder.mid_block.resnets.0",
        ch * 4,
        ch * 4,
        name="vae.mid.0",
    )
    x = _flux2_attention(
        b,
        x,
        "decoder.mid_block.attentions.0",
        name="vae.mid.attn",
        channels=ch * 4,
        moss=True,
    )
    x = _resnet(
        b,
        x,
        "decoder.mid_block.resnets.1",
        ch * 4,
        ch * 4,
        name="vae.mid.1",
    )
    in_channels = ch * 4
    for index, (level, mult) in enumerate(((0, 4), (1, 4), (2, 2), (3, 1))):
        out_channels = ch * mult
        for j in range(3):
            prefix = f"decoder.up_blocks.{level}.resnets.{j}"
            x = _resnet(
                b,
                x,
                prefix,
                in_channels,
                out_channels,
                name=f"vae.up.{level}.{j}",
            )
            in_channels = out_channels
        if index < 3:
            prefix = f"decoder.up_blocks.{level}.upsamplers.0.conv"
            x = b.upsample(x, name=f"vae.up.{level}.resize")
            x = b.conv(
                x,
                prefix + ".weight",
                bias=prefix + ".bias",
                padding=1,
            )
    x = b.group_norm(
        x,
        groups=32,
        eps=1e-6,
        name="vae.norm_out",
        scale="decoder.conv_norm_out.weight",
        bias="decoder.conv_norm_out.bias",
    )
    x = _silu_nhwc(b, x, name="vae.final_silu")
    x = b.conv(
        x,
        "decoder.conv_out.weight",
        bias="decoder.conv_out.bias",
        padding=1,
    )
    out = b.buffer("image", (resolution, resolution, 3), "float32", role="output")
    graph(
        "copy_buffer",
        dict(n=resolution * resolution * 3, dtype="float32"),
        x.view((resolution * resolution * 3,)),
        out.view((resolution * resolution * 3,)),
    )
    graph.diffusion_sources = (weights, b.derived)
    return graph