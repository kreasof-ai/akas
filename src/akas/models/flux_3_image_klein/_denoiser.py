"""FLUX.3 Image Klein denoising transformer."""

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
_join_rows = _denoise.join_rows
_mod_pair = _denoise.mod_pair
_split_parts = _denoise.split_parts
Builder = _layers.Builder
rope_tables = _text.rope_tables
ArrayWeights = _weights.ArrayWeights


def _flux_time(builder, weights, timestep, *, label, prefix="time_in"):
    graph = builder.graph
    w1 = weights.constant(graph, prefix + ".in_layer.weight")
    b1 = builder.constant(
        "derived.time_in.in_layer.bias", np.zeros(3072, dtype=np.float32)
    )
    w2 = weights.constant(graph, prefix + ".out_layer.weight")
    b2 = builder.constant(
        "derived.time_in.out_layer.bias", np.zeros(3072, dtype=np.float32)
    )
    out = graph.buffer(prefix + ".time." + label, (3072,), "float32")
    graph(
        "timestep_embedding",
        dict(dim=256, hidden=3072, scale=1000.0),
        timestep,
        w1,
        b1,
        w2,
        b2,
        out,
    )
    return out.view((1, 3072))


def flux3_graph(weights, resolution, context_length, context_valid=None):
    side = resolution // 16
    image_tokens, text_tokens = side * side, context_length
    context_valid = text_tokens if context_valid is None else context_valid
    total = image_tokens + text_tokens
    graph = Graph(contract="reference")
    derived = ArrayWeights()
    b = Builder(graph, weights, derived=derived)
    latent = _input(graph, "latent", (image_tokens, 128))
    context = _input(graph, "context", (text_tokens, 20480))
    timestep = _input(graph, "timestep", (1,))
    zero_timestep = _input(graph, "zero_timestep", (1,))
    target_timestep = _input(graph, "target_timestep", (1,))
    index = _input(graph, "mod_index", (total,), "int32")
    image_index = b.constant(
        "derived.image_index", np.zeros(image_tokens, dtype=np.int32)
    )
    text_index = b.constant("derived.text_index", np.zeros(text_tokens, dtype=np.int32))
    image_vec = _flux_time(b, weights, timestep, label="image")
    clean_vec = _flux_time(b, weights, zero_timestep, label="clean")
    if "ref_time_in.in_layer.weight" in weights.tensors:
        reference_vec = _flux_time(
            b, weights, target_timestep, label="reference", prefix="ref_time_in"
        )
        image_vec = b.add(image_vec, reference_vec, name="flux.image.reference_time")
        clean_vec = b.add(clean_vec, reference_vec, name="flux.text.reference_time")
    image_mod_vec = b.silu(image_vec, name="flux.image.mod_silu")
    clean_mod_vec = b.silu(clean_vec, name="flux.text.mod_silu")
    image_early = _mod_pair(
        b,
        b.linear(image_mod_vec, "early_stream_modulations.image.lin.weight"),
        "flux.image.early",
    )
    text_early = _mod_pair(
        b,
        b.linear(clean_mod_vec, "early_stream_modulations.txt.lin.weight"),
        "flux.text.early",
    )
    image_single = _mod_pair(
        b,
        b.linear(image_mod_vec, "single_stream_modulations.image.lin.weight"),
        "flux.image.single",
    )
    text_single = _mod_pair(
        b,
        b.linear(clean_mod_vec, "single_stream_modulations.txt.lin.weight"),
        "flux.text.single",
    )
    image_mods = [
        _join_rows(b, image_single[i], text_single[i], name=f"flux.single.{i}")
        for i in range(3)
    ]
    image_positions = np.array(
        [[0, y * 0.5, x * 0.5, 0] for y in range(side) for x in range(side)],
        dtype=np.float32,
    )
    text_positions = np.array(
        [[0, 0, 0, i] for i in range(text_tokens)], dtype=np.float32
    )
    image_cos, image_sin = rope_tables(
        image_positions, [32, 32, 32, 32], 10000.0, interleaved=True
    )
    text_cos, text_sin = rope_tables(
        text_positions, [32, 32, 32, 32], 10000.0, interleaved=True
    )
    image_cos = b.constant("flux.image.cos", image_cos)
    image_sin = b.constant("flux.image.sin", image_sin)
    text_cos = b.constant("flux.text.cos", text_cos)
    text_sin = b.constant("flux.text.sin", text_sin)

    def block(x, prefix, mod, cos, sin, idx, name):
        shift, scale, gate = mod
        hidden = b.layer_norm(x, eps=1e-6, name=name + ".norm")
        hidden = b.modulate(hidden, scale, shift, idx, name=name + ".mod")
        q = b.linear(hidden, prefix + ".q_proj.weight")
        k = b.linear(hidden, prefix + ".k_proj.weight")
        v = b.linear(hidden, prefix + ".v_proj.weight")
        q = b.rms(
            q.view((q.shape[0] * 24, 128)),
            weights.constant(graph, prefix + ".norm.query_norm.scale"),
            eps=1e-6,
            name=name + ".qnorm",
        ).view((q.shape[0], 24, 128))
        k = b.rms(
            k.view((q.shape[0] * 24, 128)),
            weights.constant(graph, prefix + ".norm.key_norm.scale"),
            eps=1e-6,
            name=name + ".knorm",
        ).view((q.shape[0], 24, 128))
        q = b.rope(q, cos, sin, interleaved=True, name=name + ".qrope")
        k = b.rope(k, cos, sin, interleaved=True, name=name + ".krope")
        attended = b.attention(
            q.view((q.shape[0], 3072)),
            k.view((q.shape[0], 3072)),
            v,
            heads=24,
            kv_heads=24,
            name=name + ".attention",
        )
        attended = b.linear(attended, prefix + ".attn_out.weight")
        mlp = b.linear(hidden, prefix + ".mlp_in.weight")
        mlp = b.swiglu_packed(mlp, name=name + ".swiglu")
        mlp = b.linear(mlp, prefix + ".mlp_out.weight")
        return b.gated_add(
            x, b.add(attended, mlp, name=name + ".sum"), gate, idx, name=name + ".out"
        )

    image = b.linear(latent, "emb_in.image.weight")
    text = b.linear(context, "txt_in.weight")
    for i in range(5):
        image = block(
            image,
            f"content_mode_blocks.image.{i}",
            image_early,
            image_cos,
            image_sin,
            image_index,
            f"flux.image_block.{i}",
        )
        text = block(
            text,
            f"txt_mode_blocks.{i}",
            text_early,
            text_cos,
            text_sin,
            text_index,
            f"flux.text_block.{i}",
        )
    joint = b.concat(image, text, name="flux.joint")
    joint_cos, joint_sin = rope_tables(
        np.concatenate((image_positions, text_positions), axis=0),
        [32, 32, 32, 32],
        10000.0,
        interleaved=True,
    )
    joint_cos = b.constant("flux.joint.cos", joint_cos)
    joint_sin = b.constant("flux.joint.sin", joint_sin)
    for i in range(28):
        joint = block(
            joint,
            f"single_blocks.{i}",
            image_mods,
            joint_cos,
            joint_sin,
            index,
            f"flux.single_block.{i}",
        )
    image = b.slice(joint, 0, image_tokens, name="flux.image_out")
    final_mod = b.linear(
        image_mod_vec,
        "final_layer.image.adaLN_modulation.1.weight",
    )
    shift, scale = _split_parts(b, final_mod, 2, 3072, "flux.final_mod")
    image = b.layer_norm(image, eps=1e-6, name="flux.final.norm")
    image = b.modulate(
        image,
        scale,
        shift,
        image_index,
        name="flux.final.mod",
    )
    graph.diffusion_sources = (weights, derived)
    return graph, b.linear(image, "final_layer.image.linear.weight")


def denoiser_graph(weights, resolution, context_length, context_valid):
    return flux3_graph(weights, resolution, context_length, context_valid)
