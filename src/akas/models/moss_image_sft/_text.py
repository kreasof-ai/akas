"""Qwen3.5 text conditioning for MOSS-Image-SFT."""

from __future__ import annotations

import numpy as np

from akas.graph import Graph
from ._layers import api as layers_api
from ._text_common import api as text_api
from ._weights_common import api as weights_api

_layers = layers_api()
_text = text_api()
_weights = weights_api()
Builder = _layers.Builder
_copy_output = _text.copy_output
rope_tables = _text.rope_tables
ArrayWeights = _weights.ArrayWeights


def token_ids(tokenizer_path, text):
    from akas.text.tokenizer import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_path)
    prompt = text
    full = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return tokenizer.encode(full, parse_special=True)


def context_length(token_count):
    return token_count


def moss_text_graph(checkpoint, token_ids, out_layer=32):
    """Qwen3.5 hybrid text encoder with its final normalized hidden state."""
    from akas.memory.layouts import hybrid_state_specs
    from akas.models.qwen35 import architecture_factory
    from akas.ops.gdn.definition import gated_delta
    from akas.ops.linear.definition import project

    architecture = architecture_factory()

    config = checkpoint.config
    n = len(token_ids)
    graph = Graph(contract="reference")
    weights = checkpoint.graph_weights(graph, provider="cuda", branch="text")
    builder = Builder(graph, checkpoint, derived=ArrayWeights())
    tokens = graph.buffer("tokens", (n,), "int32", role="input")
    mapping = graph.buffer("mapping", (1,), "int32", role="input")
    positions = graph.buffer("positions", (1,), "int32", role="input")
    lengths = graph.buffer("lengths", (1,), "int32", role="input")
    flat_positions = graph.buffer("flat_positions", (n,), "int32", role="input")
    active = graph.buffer("active", (n,), "int32", role="input")
    controls = dict(
        parameters=dict(slots=1, chunk=n, pool=1),
        mapping=mapping,
        positions=positions,
        lengths=lengths,
        flat_positions=flat_positions,
        active=active,
    )
    states = {
        layer: [
            graph.buffer(
                f"state.{layer}.{index}",
                spec.shape,
                spec.dtype,
                role="state",
            )
            for index, spec in enumerate(specs)
        ]
        for layer, specs in hybrid_state_specs(
            config, 1, n, kv_dtype="bfloat16", provider="cuda"
        ).items()
    }
    cos, sin = rope_tables(
        np.arange(n), [config.rotary_dim], config.theta, interleaved=False
    )
    cos = builder.constant("derived.text.cos", cos)
    sin = builder.constant("derived.text.sin", sin)
    residual = graph.buffer("residual", (n, config.width), "float32")

    def norm_weight(name):
        # Qwen3.5 GGUF stores zero-centered norm weights; the native model
        # applies a unit offset at runtime.
        value = checkpoint.read(name) + np.float32(1.0)
        return builder.constant("derived.moss.norm." + name, value)

    from akas.ops.vocabulary.definition import embed

    embed(
        graph,
        tokens,
        weights[architecture(config, checkpoint).embedding],
        residual,
        rows=n,
        width=config.width,
        vocab=config.vocab,
    )
    x = residual
    for block in architecture(config, checkpoint).blocks:
        if block.index >= out_layer:
            break
        normal = builder.rms(
            x,
            norm_weight(block.input_norm + ".weight"),
            eps=config.epsilon,
            name=block.prefix + "input_norm",
        )
        if block.mixer == "linear_attention":
            mixed = gated_delta(
                graph,
                normal,
                weights,
                states[block.index],
                controls,
                config=config,
                prefix=block.mixer_prefix,
                dtype="bfloat16",
            )
        else:
            prefix = block.mixer_prefix
            projected = project(
                graph,
                normal,
                weights[prefix + "input.weight"],
                width=config.width,
                name=prefix + "qkv",
            )
            q_gate = builder.split_columns(
                projected, 0, 2 * config.heads * config.head_dim
            )
            k = builder.split_columns(
                projected,
                2 * config.heads * config.head_dim,
                config.kv_heads * config.head_dim,
            )
            v = builder.split_columns(
                projected,
                (2 * config.heads + config.kv_heads) * config.head_dim,
                config.kv_heads * config.head_dim,
            )
            q = builder.reindex(
                q_gate,
                (n, config.heads, config.head_dim),
                (config.heads * 2 * config.head_dim, 2 * config.head_dim, 1),
                0,
                name=prefix + "q",
            )
            gate = builder.reindex(
                q_gate,
                (n, config.heads, config.head_dim),
                (config.heads * 2 * config.head_dim, 2 * config.head_dim, 1),
                config.head_dim,
                name=prefix + "gate",
            )
            q = builder.rms(
                q.view((n * config.heads, config.head_dim)),
                norm_weight(prefix + "q_norm.weight"),
                eps=config.epsilon,
                name=prefix + "q_norm",
            ).view((n, config.heads, config.head_dim))
            k = builder.rms(
                k.view((n * config.kv_heads, config.head_dim)),
                norm_weight(prefix + "k_norm.weight"),
                eps=config.epsilon,
                name=prefix + "k_norm",
            ).view((n, config.kv_heads, config.head_dim))
            q = builder.rope(
                q,
                cos,
                sin,
                interleaved=False,
                name=prefix + "q_rope",
            )
            k = builder.rope(
                k,
                cos,
                sin,
                interleaved=False,
                name=prefix + "k_rope",
            )
            attended = builder.attention(
                q.view((n, config.heads * config.head_dim)),
                k.view((n, config.kv_heads * config.head_dim)),
                v.view((n, config.kv_heads * config.head_dim)),
                heads=config.heads,
                kv_heads=config.kv_heads,
                name=prefix + "attention",
                causal=True,
            )
            # Qwen3.5 gates the attention output before the output projection.
            attended = builder.sigmoid_mul(
                attended,
                gate.view((n, config.heads * config.head_dim)),
                name=prefix + "gated_attention",
            )
            mixed = project(
                graph,
                attended,
                weights[prefix + "o_proj.weight"],
                width=config.width,
                name=prefix + "attn_out",
            )
        x = builder.add(x, mixed, name=block.prefix + "attn_residual")
        normal = builder.rms(
            x,
            norm_weight(block.post_norm + ".weight"),
            eps=config.epsilon,
            name=block.prefix + "post_norm",
        )
        projected = project(
            graph,
            normal,
            weights[block.feed_forward_prefix + "input.weight"],
            width=config.width,
            name=block.prefix + "ffn_projection",
        )
        activated = builder.swiglu_packed(projected, name=block.prefix + "swiglu")
        down = project(
            graph,
            activated,
            weights[block.feed_forward_prefix + "down_proj.weight"],
            width=config.width,
            name=block.prefix + "ffn_out",
        )
        x = builder.add(x, down, name=block.prefix + "ffn_residual")
    if out_layer >= len(config.layers):
        x = builder.rms(
            x,
            norm_weight("model.language_model.norm.weight"),
            eps=config.epsilon,
            name="final_norm",
        )
    _copy_output(graph, x, f"hidden.{out_layer}")
    _prune(graph)
    graph.diffusion_sources = (checkpoint, builder.derived)
    return graph


def _prune(graph):
    used = set()
    for call in graph.calls:
        used.update(call.arguments)
        used.update(call.bindings.values())
    for name, value in graph.buffers.items():
        if value.role in ("input", "output"):
            used.add(name)
    for name in tuple(used):
        base = graph.buffers[name].alias_of
        while base is not None:
            used.add(base)
            base = graph.buffers[base].alias_of
    graph.retain_buffers(used)


def text_catalog():
    """Use the native bf16 GDN kernels inside the reference text graph."""
    from dataclasses import replace

    from akas.ops.planning import planning_rules

    implementations = tuple(
        implementation
        for module in planning_rules()
        for implementation in getattr(module, "IMPLEMENTATIONS", ())
    )
    kinds = {"gdn_conv", "gdn_prepare", "gdn_norm", "gdn_scan"}
    catalog = []
    for implementation in implementations:
        if (
            implementation.kind in kinds
            and implementation.provider == "cuda"
            and implementation.contract in ("reference", "bf16")
        ):
            continue
        catalog.append(implementation)
    for implementation in implementations:
        if (
            implementation.kind in kinds
            and implementation.provider == "cuda"
            and implementation.contract == "bf16"
        ):
            catalog.append(
                replace(
                    implementation,
                    contract="reference",
                    priority=100,
                    name=implementation.identifier + ".reference",
                )
            )
    return tuple(catalog)


def moss_tokenizer(path):
    from akas.text.tokenizer import Tokenizer

    return Tokenizer.from_file(path)
