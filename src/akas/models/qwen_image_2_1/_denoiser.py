"""Qwen-Image-2.1 denoising transformer."""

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
_time_mlp = _denoise.time_mlp


def qwen21_graph(weights, resolution, context_length):
    side = resolution // 16
    image_tokens, text_tokens = side * side, context_length
    total = image_tokens + text_tokens
    graph = Graph(contract="reference")
    derived = ArrayWeights()
    b = Builder(graph, weights, derived=derived)
    latent = _input(graph, "latent", (image_tokens, 64))
    context = _input(graph, "context", (text_tokens, 4096))
    timestep = _input(graph, "timestep", (1,))
    zero_timestep = _input(graph, "zero_timestep", (1,))
    index = _input(graph, "mod_index", (total,), "int32")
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
