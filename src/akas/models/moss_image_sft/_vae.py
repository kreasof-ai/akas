"""FLUX.2 autoencoder decoder for MOSS-Image-SFT."""

from __future__ import annotations

from akas.graph import Graph
from ._layers import api as layers_api
from ._vae_common import api as vae_api
from ._weights_common import api as weights_api

_layers = layers_api()
_vae = vae_api()
_weights = weights_api()
Builder = _layers.Builder
ArrayWeights = _weights.ArrayWeights
_input = _vae.input
_denormalize = _vae.denormalize
_image_01 = _vae.image_01
_raw_output = _vae.raw_output
_silu_nhwc = _vae.silu_nhwc
_resnet = _vae.resnet
_flux2_attention = _vae.flux2_attention
FLUX2_MEAN = _vae.flux2_mean
FLUX2_STD = _vae.flux2_std


def vae_graph(weights, resolution, *, raw=False):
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
    cuts = []
    x = _resnet(
        b,
        x,
        "decoder.mid_block.resnets.0",
        ch * 4,
        ch * 4,
        name="vae.mid.0",
    )
    cuts.append(x.name)
    x = _flux2_attention(
        b,
        x,
        "decoder.mid_block.attentions.0",
        name="vae.mid.attn",
        channels=ch * 4,
        moss=True,
    )
    cuts.append(x.name)
    x = _resnet(
        b,
        x,
        "decoder.mid_block.resnets.1",
        ch * 4,
        ch * 4,
        name="vae.mid.1",
    )
    cuts.append(x.name)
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
            cuts.append(x.name)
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
            cuts.append(x.name)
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
    if raw:
        _raw_output(b, x)
    else:
        _image_01(b, x)
    graph.diffusion_sources = (weights, b.derived)
    graph.diffusion_cuts = tuple(cuts)
    return graph
