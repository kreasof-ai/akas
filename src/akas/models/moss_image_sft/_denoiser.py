"""MOSS-Image-SFT denoising transformer."""

from __future__ import annotations

import numpy as np

from akas.graph import Graph
from ._denoise_common import api as denoise_api
from ._layers import api as layers_api
from ._text_common import api as text_api
from ._weights_common import api as weights_api

_denoise = denoise_api()
_layers = layers_api()
_text = text_api()
_weights = weights_api()
_input = _denoise.input
_split_parts = _denoise.split_parts
Builder = _layers.Builder
rope_tables = _text.rope_tables
ArrayWeights = _weights.ArrayWeights


def _moss_time(builder, weights, timestep):
    graph = builder.graph
    w1 = weights.constant(graph, "time_embedding.0.weight")
    b1 = weights.constant(graph, "time_embedding.0.bias")
    w2 = weights.constant(graph, "time_embedding.2.weight")
    b2 = weights.constant(graph, "time_embedding.2.bias")
    out = graph.buffer("time_embedding.time", (3072,), "float32")
    graph(
        "timestep_embedding",
        dict(dim=256, hidden=3072, scale=1.0),
        timestep,
        w1,
        b1,
        w2,
        b2,
        out,
    )
    return out.view((1, 3072))


def moss_graph(weights, resolution, context_length, *, negative=False):
    side = resolution // 16
    image_tokens, text_tokens = side * side, context_length
    total = image_tokens + text_tokens
    graph = Graph(contract="reference")
    derived = ArrayWeights()
    b = Builder(graph, weights, derived=derived)
    latent = _input(graph, "latent", (image_tokens, 128))
    context = _input(graph, "context", (text_tokens, 4096))
    timestep = _input(graph, "timestep", (1,))
    zero_index = b.constant("derived.moss.zero_index", np.zeros(total, dtype=np.int32))
    time = _moss_time(b, weights, timestep)
    shared = b.linear(
        time, "shared_block_modulation.weight", bias="shared_block_modulation.bias"
    )
    mod = _split_parts(b, shared, 6, 3072, "moss.mod")
    head_mod = b.linear(
        time,
        "video_head_modulation.weight",
        bias="video_head_modulation.bias",
    )
    head_mod = _split_parts(b, head_mod, 2, 3072, "moss.head_mod")

    def text_block(x, i):
        prefix = f"text_embedder.blocks.{i}"
        y = b.rms(
            x,
            weights.constant(graph, prefix + ".norm1.weight"),
            eps=1e-6,
            name=f"moss.text.{i}.norm1",
        )
        qkv = b.linear(y, prefix + ".qkv.weight", bias=prefix + ".qkv.bias")
        q, k, v = _split_parts(b, qkv, 3, 3072, f"moss.text.{i}.qkv")
        q = b.rms(
            q.view((q.shape[0] * 24, 128)),
            weights.constant(graph, prefix + ".q_norm.weight"),
            eps=1e-6,
            name=f"moss.text.{i}.qnorm",
        ).view((q.shape[0], 24, 128))
        k = b.rms(
            k.view((k.shape[0] * 24, 128)),
            weights.constant(graph, prefix + ".k_norm.weight"),
            eps=1e-6,
            name=f"moss.text.{i}.knorm",
        ).view((q.shape[0], 24, 128))
        q = b.rope(
            q, text_cos, text_sin, interleaved=False, name=f"moss.text.{i}.qrope"
        )
        k = b.rope(
            k, text_cos, text_sin, interleaved=False, name=f"moss.text.{i}.krope"
        )
        attended = b.attention(
            q.view((q.shape[0], 3072)),
            k.view((q.shape[0], 3072)),
            v,
            heads=24,
            kv_heads=24,
            name=f"moss.text.{i}.attention",
        )
        attended = b.linear(
            attended, prefix + ".proj.weight", bias=prefix + ".proj.bias"
        )
        x = b.add(x, attended, name=f"moss.text.{i}.attn_residual")
        y = b.rms(
            x,
            weights.constant(graph, prefix + ".norm2.weight"),
            eps=1e-6,
            name=f"moss.text.{i}.norm2",
        )
        up = b.linear(y, prefix + ".ffn_up.weight", bias=prefix + ".ffn_up.bias")
        gate = b.linear(y, prefix + ".ffn_gate.weight", bias=prefix + ".ffn_gate.bias")
        hidden = b.situ(up, gate, name=f"moss.text.{i}.situ")
        down = b.linear(
            hidden, prefix + ".ffn_down.weight", bias=prefix + ".ffn_down.bias"
        )
        return b.add(x, down, name=f"moss.text.{i}.ffn_residual")

    text_positions = np.array(
        [[0, i, 0, 0] for i in range(text_tokens)], dtype=np.float32
    )
    text_cos, text_sin = rope_tables(
        text_positions, [32, 32, 32, 32], 10000.0, interleaved=False
    )
    text_cos = b.constant("moss.text.cos", text_cos)
    text_sin = b.constant("moss.text.sin", text_sin)
    text = b.linear(
        context,
        "text_embedder.proj.weight",
        bias="text_embedder.proj.bias",
    )
    for i in range(2):
        text = text_block(text, i)
    image = b.linear(
        latent,
        "video_embedder.weight",
        bias="video_embedder.bias",
    )
    joint = b.concat(image, text, name="moss.joint")
    image_positions = np.array(
        [
            [
                0,
                text_tokens,
                y - (side - 1) / 2,
                x - (side - 1) / 2,
            ]
            for y in range(side)
            for x in range(side)
        ],
        dtype=np.float32,
    )
    joint_positions = np.concatenate((image_positions, text_positions), axis=0)
    joint_cos, joint_sin = rope_tables(
        joint_positions, [32, 32, 32, 32], 10000.0, interleaved=False
    )
    joint_cos = b.constant("moss.joint.cos", joint_cos)
    joint_sin = b.constant("moss.joint.sin", joint_sin)

    for i in range(42):
        if negative and i == 22:
            continue
        prefix = f"layers.{i}"
        y = b.rms(
            joint,
            weights.constant(graph, prefix + ".norm1.weight"),
            eps=1e-6,
            name=f"moss.layer.{i}.norm1",
        )
        y = b.modulate(y, mod[1], mod[0], zero_index, name=f"moss.layer.{i}.mod1")
        q = b.linear(y, prefix + ".proj.q.weight")
        k = b.linear(y, prefix + ".proj.k.weight")
        v = b.linear(y, prefix + ".proj.v.weight")
        q = b.rms(
            q.view((q.shape[0] * 24, 128)),
            weights.constant(graph, prefix + ".q_norm.weight"),
            eps=1e-6,
            name=f"moss.layer.{i}.qnorm",
        ).view((q.shape[0], 24, 128))
        k = b.rms(
            k.view((k.shape[0] * 24, 128)),
            weights.constant(graph, prefix + ".k_norm.weight"),
            eps=1e-6,
            name=f"moss.layer.{i}.knorm",
        ).view((q.shape[0], 24, 128))
        q = b.rope(
            q,
            joint_cos,
            joint_sin,
            interleaved=False,
            name=f"moss.layer.{i}.qrope",
        )
        k = b.rope(
            k,
            joint_cos,
            joint_sin,
            interleaved=False,
            name=f"moss.layer.{i}.krope",
        )
        attended = b.attention(
            q.view((q.shape[0], 3072)),
            k.view((q.shape[0], 3072)),
            v,
            heads=24,
            kv_heads=24,
            name=f"moss.layer.{i}.attention",
        )
        attended = b.linear(attended, prefix + ".proj.o.weight")
        joint = b.gated_add(
            joint,
            attended,
            mod[2],
            zero_index,
            name=f"moss.layer.{i}.attn_gate",
        )
        y = b.rms(
            joint,
            weights.constant(graph, prefix + ".norm2.weight"),
            eps=1e-6,
            name=f"moss.layer.{i}.norm2",
        )
        y = b.modulate(y, mod[4], mod[3], zero_index, name=f"moss.layer.{i}.mod2")
        up_gate = b.linear(y, prefix + ".proj.ffn_up_gate.weight")
        hidden_part = b.split_columns(up_gate, 0, 8192, name=f"moss.layer.{i}.ffn_up")
        gate_part = b.split_columns(
            up_gate, 8192, 8192, name=f"moss.layer.{i}.ffn_gate_values"
        )
        hidden = b.situ(hidden_part, gate_part, name=f"moss.layer.{i}.situ")
        down = b.linear(hidden, prefix + ".proj.ffn_down.weight")
        joint = b.gated_add(
            joint,
            down,
            mod[5],
            zero_index,
            name=f"moss.layer.{i}.ffn_gate",
        )
    image = b.slice(joint, 0, image_tokens, name="moss.image_out")
    image = b.rms(
        image,
        weights.constant(graph, "final_norm_video.weight"),
        eps=1e-6,
        name="moss.final.norm",
    )
    image = b.modulate(
        image,
        head_mod[1],
        head_mod[0],
        b.constant("derived.moss.image_index", np.zeros(image_tokens, dtype=np.int32)),
        name="moss.final.mod",
    )
    graph.diffusion_sources = (weights, derived)
    return graph, b.linear(image, "final_linear_video.weight")


def denoiser_graph(weights, resolution, context_length, *, negative=False):
    return moss_graph(weights, resolution, context_length, negative=negative)
