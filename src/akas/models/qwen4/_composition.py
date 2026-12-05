"""Qwen4 hybrid graph construction; public entry is model.compose."""

from __future__ import annotations

from akas.graph import Graph
from akas.memory.layouts import hybrid_state_specs


def _linear(graph, x, weight, out, *, rows):
    columns, depth = weight.shape
    graph(
        "bf16_linear",
        dict(r=rows, k=depth, o=columns),
        x,
        weight,
        out,
    )
    return out


def _qsa(graph, b, kc, vc, ks, vs, mapping, parameters):
    rows, chunk = parameters["slots"], parameters["chunk"]
    quantized = ks is not None
    if quantized:
        parameters = dict(parameters, kv_dtype="nvfp4")
    if chunk > 1 or rows > 64:
        graph(
            "qsa_attention",
            parameters,
            b["attq_normal"],
            kc,
            vc,
            *((ks, vs) if quantized else ()),
            b["qsa_indices"],
            b["attq"],
            mapping,
            b["att_out"],
        )
        return
    splits = min(32, max(2, 64 // rows))
    p = dict(parameters, splits=splits)
    graph(
        "qsa_partial",
        p,
        b["attq_normal"],
        kc,
        vc,
        *((ks, vs) if quantized else ()),
        b["qsa_indices"],
        mapping,
        b["qsa_partial"],
        b["qsa_stats"],
    )
    graph("qsa_merge", p, b["qsa_partial"], b["qsa_stats"], b["attq"], b["att_out"])


def _fused_experts(b, weights, config, *, count, emit, cache, block_m):
    """Share the routed gate/up input and emit the FP8 down input directly."""
    bits, scales = cache.get("normal", emit)
    common = dict(
        r=count,
        top=config.top_k,
        experts=config.experts,
        block_m=block_m,
        compact=True,
    )
    routes = dict(
        counts=b["counts"],
        routes=b["routes"],
        tile_experts=b["tile_experts"],
        tile_offsets=b["tile_offsets"],
    )
    packed = "expert_offsets" in b
    if packed:
        tiling = dict(
            r=count, top=config.top_k, experts=config.experts, max_block_m=block_m
        )
        emit(
            "expert_tile_map",
            tiling,
            counts=routes["counts"],
            tile_experts=routes["tile_experts"],
            tile_rows=routes["tile_offsets"],
        )
        emit(
            "expert_pack",
            {**tiling, "k": config.width},
            x=bits,
            activation_scales=scales,
            **routes,
            packed=b["expert_input"],
            packed_scales=b["expert_input_scales"],
            expert_offsets=b["expert_offsets"],
        )
        bits, scales = b["expert_input"], b["expert_input_scales"]
        activation_bits, activation_scales = (
            b["expert_down_input"],
            b["expert_down_scales"],
        )
        common.update(tile_map=True, max_block_m=block_m, packed_input=True)
        routes["expert_offsets"] = b["expert_offsets"]
    else:
        activation_bits, activation_scales = cache.storage("expert_activation")
        emit(
            "expert_tiles",
            common,
            **{key: value for key, value in routes.items() if key != "routes"},
        )
    emit(
        "fp8_expert_swiglu",
        dict(
            common,
            o=config.expert_width,
            k=config.width,
            routed_input=False,
            partitions=1,
            product_dtype="bfloat16",
            activation_dtype="bfloat16",
            **({"packed_output": True} if packed else {}),
        ),
        x=bits,
        activation_scales=scales,
        w=weights["mlp.experts.gate_proj.weight"],
        scales=weights["mlp.experts.gate_proj.weight_scale_inv"],
        w2=weights["mlp.experts.up_proj.weight"],
        scales2=weights["mlp.experts.up_proj.weight_scale_inv"],
        **routes,
        out=activation_bits,
        output_scales=activation_scales,
    )
    emit(
        "expert_partial",
        dict(
            common,
            o=config.width,
            k=config.expert_width,
            routed_input=True,
            partitions=1,
            output_dtype="bfloat16",
        ),
        x=activation_bits,
        activation_scales=activation_scales,
        w=weights["mlp.experts.down_proj.weight"],
        scales=weights["mlp.experts.down_proj.weight_scale_inv"],
        **routes,
        out=b["expert_out"],
    )


def _expert_workspace(graph, b, config, count, block_m, packed):
    from akas.ops.moe.definition import tile_capacity, tile_layouts

    capacity = tile_capacity(count, config.top_k, config.experts, block_m)
    tile_shape = (capacity,)
    if packed:
        layouts = tile_layouts({"max_block_m": block_m})
        tile_shape = (layouts, (count * config.top_k + 3) // 4 + config.experts)
        rows = capacity * block_m
        for name, scale_name, width in (
            ("expert_input", "expert_input_scales", config.width),
            ("expert_down_input", "expert_down_scales", config.expert_width),
        ):
            b[name] = graph.buffer(name, (rows, width), "uint8")
            b[scale_name] = graph.buffer(scale_name, (rows, width // 128), "float32")
        b["expert_offsets"] = graph.buffer("expert_offsets", (config.experts,), "int32")
    for name in ("tile_experts", "tile_offsets"):
        b[name] = graph.buffer(name, tile_shape, "int32")


def _moe(
    graph, b, weights, config, *, rows, chunk, count, prefill, emit, cache, fused_block
):
    top, experts = config.top_k, config.experts
    prefix = "moe."
    router = b["router"]
    shared_gate = b["shared_gate"]
    _linear(graph, b["normal"], weights["mlp.gate.weight"], router, rows=count)
    _linear(
        graph,
        b["normal"],
        weights["mlp.shared_expert_gate.weight"],
        shared_gate,
        rows=count,
    )
    graph(
        "router",
        dict(r=count, experts=experts, top=top),
        router,
        b["ids"],
        b["router_weights"],
    )
    graph(
        "round_bf16",
        dict(r=count, width=top),
        b["router_weights"],
        b["router_weights_rounded"],
    )
    if prefill or fused_block:
        graph(
            "expert_routes",
            dict(
                slots=rows,
                chunk=chunk,
                experts=experts,
                top=top,
                **({"bucket_policy": True} if not prefill else {}),
            ),
            b["ids"],
            b["flat_active"],
            b["counts"],
            b["routes"],
        )
    else:
        graph(
            "moe_groups",
            dict(r=count, top=top),
            b["ids"],
            b["experts"],
            b["routes"],
        )

    if fused_block:
        _fused_experts(
            b, weights, config, count=count, emit=emit, cache=cache, block_m=fused_block
        )
    else:
        _separate_experts(
            graph,
            b,
            weights,
            config,
            count=count,
            prefill=prefill,
            emit=emit,
            cache=cache,
        )
    shared_g = b["shared_g"]
    shared_u = b["shared_u"]
    _linear(
        graph,
        b["normal"],
        weights["mlp.shared_expert.gate_proj.weight"],
        shared_g,
        rows=count,
    )
    _linear(
        graph,
        b["normal"],
        weights["mlp.shared_expert.up_proj.weight"],
        shared_u,
        rows=count,
    )
    graph(
        "swiglu",
        dict(r=count, c=512, round_inputs=True, round_dtype="bfloat16"),
        shared_g,
        shared_u,
        b["shared_activation"],
    )
    _linear(
        graph,
        b["shared_activation"],
        weights["mlp.shared_expert.down_proj.weight"],
        b["shared_out"],
        rows=count,
    )
    graph(
        "moe_combine",
        dict(
            r=count,
            top=top,
            c=config.width,
            **({"expert_dtype": "bfloat16"} if fused_block else {}),
        ),
        b["expert_out"],
        b["router_weights_rounded"],
        b["shared_out"],
        shared_gate,
        b["ffn"],
    )


def _separate_experts(graph, b, weights, config, *, count, prefill, emit, cache):
    top, experts = config.top_k, config.experts

    def expert(name, source, out, o, k, routed):
        if prefill:
            bits, scale = cache.get(source, emit)
            emit(
                "fp8_experts",
                dict(
                    r=count,
                    experts=experts,
                    top=top,
                    o=o,
                    k=k,
                    routed_input=routed,
                ),
                x=bits,
                activation_scales=scale,
                w=weights[name + ".weight"],
                scales=weights[name + ".weight_scale_inv"],
                counts=b["counts"],
                routes=b["routes"],
                out=b[out],
            )
        else:
            graph(
                "fp8_experts",
                dict(
                    r=count,
                    experts=experts,
                    top=top,
                    o=o,
                    k=k,
                    routed_input=routed,
                ),
                b[source],
                weights[name + ".weight"],
                weights[name + ".weight_scale_inv"],
                b["experts"],
                b["routes"],
                b[out],
            )

    expert("mlp.experts.gate_proj", "normal", "expert_g", 512, 2048, False)
    expert("mlp.experts.up_proj", "normal", "expert_u", 512, 2048, False)
    emit(
        "swiglu_experts",
        dict(
            r=count,
            top=top,
            c=512,
            round_inputs=True,
            round_dtype="bfloat16",
        ),
        g=b["expert_g"],
        u=b["expert_u"],
        out=b["expert_activation"],
    )
    expert(
        "mlp.experts.down_proj",
        "expert_activation",
        "expert_out",
        2048,
        512,
        True,
    )


def compose_program(
    checkpoint,
    *,
    rows,
    chunk,
    max_requests,
    max_context,
    provider="cuda",
    phase=None,
    **model_options,
):
    if provider != "cuda":
        raise ValueError("Qwen4 currently requires CUDA")
    if phase not in (None, "decode", "prefill"):
        raise ValueError("Qwen4 AR supports decode and prefill phases")
    if model_options:
        unknown = set(model_options) - {
            "sparse_prefill",
            "snapshots",
            "kv_dtype",
            "fused_experts",
            "packed_experts",
            "gdn_state_dtype",
        }
        if unknown:
            raise ValueError(f"unknown Qwen4 model options: {sorted(unknown)}")
    kv_dtype = model_options.get("kv_dtype", "bfloat16")
    if kv_dtype not in ("bfloat16", "nvfp4"):
        raise ValueError("Qwen4 KV state must be BF16 or NVFP4")
    prefill = chunk > 1
    count = rows * chunk
    fused = model_options.get("fused_experts", False)
    if type(fused) is not bool:
        raise ValueError("fused_experts must be a boolean")
    packed = model_options.get("packed_experts", False)
    if type(packed) is not bool or (packed and not fused):
        raise ValueError("packed_experts requires fused_experts")
    fused_block = (64 if count > 2048 else 32 if prefill else 16) if fused else None
    config = checkpoint.config
    recurrent_dtype = model_options.get("gdn_state_dtype", "float32")
    if recurrent_dtype not in ("float32", "bfloat16", "int8"):
        raise ValueError("Qwen4 recurrent state must be FP32, BF16 or INT8")
    sparse_prefill = model_options.get("sparse_prefill", max_context > 2176)
    snapshots = {}
    graph = Graph(contract="block-fp8", phase="prefill" if prefill else "decode")
    specs = checkpoint.storage_specs(pack_experts=True)
    weights = {
        name: graph.buffer(name, shape, dtype, role="weight")
        for name, (shape, dtype) in specs.items()
    }
    states = {}
    for layer, layer_specs in hybrid_state_specs(
        config,
        max_requests,
        max_context,
        kv_dtype=kv_dtype,
        provider=provider,
        recurrent_dtype=recurrent_dtype,
    ).items():
        states[layer] = [
            graph.buffer(
                f"state.{layer}.{index}",
                spec.shape,
                recurrent_dtype
                if index == 0
                and config.layers[layer] == "linear_attention"
                and recurrent_dtype != "int8"
                else spec.dtype,
                role="state",
            )
            for index, spec in enumerate(layer_specs)
        ]
        if config.layers[layer] == "full_attention":
            states[layer].extend(
                [
                    graph.buffer(
                        f"state.{layer}.qsa_compressed",
                        (max_requests, (max_context + 3) // 4, config.indexer_dim),
                        "bfloat16",
                        role="state",
                    ),
                    graph.buffer(
                        f"state.{layer}.qsa_tail",
                        (max_requests, 3, config.indexer_dim),
                        "bfloat16",
                        role="state",
                    ),
                ]
            )
        if layer + 1 in config.ple_layer_ids:
            states[layer].extend(
                [
                    graph.buffer(
                        f"state.{layer}.ple_tokens",
                        (max_requests, 2),
                        "int32",
                        role="state",
                    ),
                    graph.buffer(
                        f"state.{layer}.ple_conv",
                        (max_requests, 9, config.hc_width),
                        "float32",
                        role="state",
                    ),
                ]
            )
    positions = graph.buffer("positions", (max_requests,), "int32", role="state")
    mapping = graph.buffer("mapping", (rows,), "int32", role="input")
    if prefill:
        tokens = graph.buffer("tokens", (count,), "int32", role="input")
        lengths = graph.buffer("lengths", (rows,), "int32", role="input")
        flat_positions = graph.buffer("flat_positions", (count,), "int32")
        flat_active = graph.buffer("flat_active", (count,), "int32")
        graph(
            "controls",
            dict(slots=rows, chunk=chunk),
            positions,
            lengths,
            flat_positions,
            flat_active,
        )
        position_rows = flat_positions
        active = flat_active
        head_active = graph.buffer("head_active", (rows,), "int32", role="input")
    else:
        tokens = graph.buffer("tokens", (rows,), "int32", role="input")
        active = graph.buffer("active", (rows,), "int32", role="input")
        lengths = active
        head_active = active
        position_rows = graph.buffer("position_rows", (rows,), "int32")
        graph(
            "gather_position",
            dict(r=rows, pool=max_requests),
            positions,
            mapping,
            position_rows,
        )
    b = {
        "residual": graph.buffer("residual", (rows, config.width), "bfloat16"),
        "normal": graph.buffer("normal", (count, config.width), "bfloat16"),
        "mixed": graph.buffer("mixed", (count, config.width), "float32"),
        "ffn": graph.buffer("ffn", (count, config.width), "float32"),
        "hyper": graph.buffer("hyper", (count, config.hc_width), "bfloat16"),
        "hyper_normed": graph.buffer(
            "hyper_normed", (count, config.hc_width), "bfloat16"
        ),
        "hyper_low": graph.buffer("hyper_low", (count, config.hc_lowrank), "bfloat16"),
        "hyper_up": graph.buffer("hyper_up", (count, config.hc_width), "float32"),
        "mix": graph.buffer(
            "mix",
            (
                count,
                (config.hc_lowrank + config.hc_count + 31) // 32 * 32,
            ),
            "float32",
        ),
        "router": graph.buffer("router", (count, config.experts), "float32"),
        "shared_gate": graph.buffer("shared_gate", (count, 1), "float32"),
        "ids": graph.buffer("ids", (count, config.top_k), "int32"),
        "router_weights": graph.buffer(
            "router_weights", (count, config.top_k), "float32"
        ),
        "router_weights_rounded": graph.buffer(
            "router_weights_rounded", (count, config.top_k), "float32"
        ),
        "expert_g": graph.buffer(
            "expert_g", (count, config.top_k, config.expert_width), "float32"
        ),
        "expert_u": graph.buffer(
            "expert_u", (count, config.top_k, config.expert_width), "float32"
        ),
        "expert_out": graph.buffer(
            "expert_out",
            (count, config.top_k, config.width),
            "bfloat16" if fused_block else "float32",
        ),
        "expert_activation": graph.buffer(
            "expert_activation", (count, config.top_k, config.expert_width), "bfloat16"
        ),
        "shared_g": graph.buffer("shared_g", (count, config.shared_width), "float32"),
        "shared_u": graph.buffer("shared_u", (count, config.shared_width), "float32"),
        "shared_activation": graph.buffer(
            "shared_activation", (count, config.shared_width), "bfloat16"
        ),
        "shared_out": graph.buffer("shared_out", (count, config.width), "float32"),
        "attq": graph.buffer(
            "attq", (count, 2 * config.heads * config.head_dim), "float32"
        ),
        "attk": graph.buffer(
            "attk", (count, config.kv_heads * config.head_dim), "float32"
        ),
        "attv": graph.buffer(
            "attv", (count, config.kv_heads * config.head_dim), "float32"
        ),
        "attq_normal": graph.buffer(
            "attq_normal", (count, config.heads, config.head_dim), "bfloat16"
        ),
        "att_out": graph.buffer(
            "att_out", (count, config.heads * config.head_dim), "bfloat16"
        ),
        "qsa_index_projection": graph.buffer(
            "qsa_index_projection",
            (
                count,
                (config.indexer_heads + config.indexer_kv_heads) * config.indexer_dim,
            ),
            "float32",
        ),
        "qsa_query": graph.buffer(
            "qsa_query", (count, config.indexer_heads, config.indexer_dim), "bfloat16"
        ),
        "qsa_key": graph.buffer("qsa_key", (count, config.indexer_dim), "bfloat16"),
        "qsa_indices": graph.buffer(
            "qsa_indices",
            (count, config.indexer_budget + config.indexer_ratio - 1),
            "int32",
        ),
        "ple_context": graph.buffer("ple_context", (count, 3), "int32"),
        "ple_embedding": graph.buffer(
            "ple_embedding", (count, config.ple_embed_dim), "bfloat16"
        ),
        "ple_key": graph.buffer("ple_key", (count, config.hc_width), "float32"),
        "ple_value": graph.buffer("ple_value", (count, config.width), "float32"),
        "ple_gated": graph.buffer("ple_gated", (count, config.hc_width), "bfloat16"),
        "ple_conv_input": graph.buffer(
            "ple_conv_input", (count, config.hc_width), "bfloat16"
        ),
        "normal_q": graph.buffer("normal_q", (count, config.width), "float32"),
        "hyper_down": graph.buffer("hyper_down", (count, config.hc_lowrank), "float32"),
        "gdn_qkv": graph.buffer("gdn_qkv", (count, config.qkv_width), "float32"),
        "gdn_conv": graph.buffer("gdn_conv", (count, config.qkv_width), "float32"),
        "gdn_z": graph.buffer("gdn_z", (count, config.value_width), "float32"),
        "gdn_a": graph.buffer("gdn_a", (count, config.value_heads), "float32"),
        "gdn_b": graph.buffer("gdn_b", (count, config.value_heads), "float32"),
        "gdn_q": graph.buffer(
            "gdn_q", (count, config.value_heads, config.key_dim), "float32"
        ),
        "gdn_k": graph.buffer(
            "gdn_k", (count, config.value_heads, config.key_dim), "float32"
        ),
        "gdn_v": graph.buffer(
            "gdn_v", (count, config.value_heads, config.value_dim), "float32"
        ),
        "gdn_g": graph.buffer("gdn_g", (count, config.value_heads), "float32"),
        "gdn_beta": graph.buffer("gdn_beta", (count, config.value_heads), "float32"),
        "gdn_scan_out": graph.buffer(
            "gdn_scan_out",
            (count, config.value_heads, config.value_dim),
            "float32",
        ),
        "gdn_normal": graph.buffer(
            "gdn_normal", (count, config.value_width), "bfloat16"
        ),
    }
    if not prefill or sparse_prefill:
        b["qsa_scores"] = graph.buffer(
            "qsa_scores", (count, (max_context + 3) // 4), "float32"
        )
    if not prefill and rows <= 64:
        splits = min(32, max(2, 64 // rows))
        b["qsa_partial"] = graph.buffer(
            "qsa_partial",
            (
                rows,
                config.kv_heads,
                splits,
                config.heads // config.kv_heads,
                config.head_dim,
            ),
            "float32",
        )
        b["qsa_stats"] = graph.buffer(
            "qsa_stats", (*b["qsa_partial"].shape[:-1], 2), "float32"
        )
    if prefill or fused_block:
        b["flat_active"] = active
    if prefill:
        b["flat_positions"] = flat_positions
    if prefill or fused_block:
        b["counts"] = graph.buffer("counts", (config.experts,), "int32")
        b["routes"] = graph.buffer("routes", (config.experts, count), "int32")
    else:
        b["experts"] = graph.buffer("experts", (count * config.top_k,), "int32")
        b["routes"] = graph.buffer("routes", (count * config.top_k, count), "int32")
    quantized = {}
    if fused_block:
        _expert_workspace(graph, b, config, count, fused_block, packed and prefill)
    if prefill or fused_block:
        from akas.compilation.quantization import FP8ActivationCache
        from akas.quantization import get

        for name in ("normal", "expert_activation"):
            source = b[name]
            storage = get("activations", "fp8").storage(source.shape, provider=provider)
            quantized[name] = (
                graph.buffer(
                    f"quantized_{name}",
                    storage.values.shape,
                    storage.values.dtype,
                ),
                graph.buffer(
                    f"scales_{name}",
                    storage.named["scales"].shape,
                    storage.named["scales"].dtype,
                ),
            )
        cache = FP8ActivationCache(b, quantized, rows=count)
    else:
        cache = None

    def emit(kind, parameters, *arguments, label=None, **bindings):
        graph(kind, parameters, *arguments, label=label, **bindings)
        if cache is not None and "out" in bindings:
            cache.invalidate(bindings["out"])

    embed = graph.buffer("embed", (count, config.width), "bfloat16")
    graph(
        "embedding",
        dict(r=count, c=config.width, vocab=config.vocab),
        tokens,
        weights["model.language_model.embed_tokens.weight"],
        embed,
    )
    graph(
        "hyper_repeat",
        dict(r=count, width=config.width, count=config.hc_count),
        embed,
        b["hyper"],
    )
    if model_options.get("snapshots"):
        snapshots["embedding"] = graph.buffer(
            "snapshot.embedding", (count, config.hc_width), "bfloat16"
        )
        graph(
            "hyper_repeat",
            dict(r=count, width=config.hc_width, count=1),
            b["hyper"],
            snapshots["embedding"],
        )
    for layer, kind in enumerate(config.layers):
        root = f"model.language_model.layers.{layer}."
        hyper = b["hyper"]
        if layer + 1 in config.ple_layer_ids:
            ple = root + "ple."
            history = states[layer][-2]
            conv_state = states[layer][-1]
            graph(
                "ngram_context",
                dict(
                    slots=rows,
                    chunk=chunk,
                    pool=max_requests,
                    eos=config.eos_token_id,
                ),
                tokens,
                mapping,
                lengths,
                positions,
                history,
                b["ple_context"],
            )
            graph(
                "ple_embed",
                dict(
                    r=count,
                    heads=config.ngram_heads,
                    width=config.indexer_dim,
                    table_rows=config.ngram_rows,
                    ngram_size=config.ngram_size,
                    heads_per_ngram=config.heads_per_ngram,
                ),
                b["ple_context"],
                weights[ple + "ple_embedding.layer_multipliers"],
                weights[ple + "ple_embedding.ngram_heads_vocab_sizes"],
                weights[ple + "ple_embedding.ngram_heads_offsets"],
                weights[ple + "ple_embedding.ngram_embedding.weight"],
                weights[ple + "ple_embedding.ngram_embedding.weight_scale"],
                b["ple_embedding"],
            )
            _linear(
                graph,
                b["ple_embedding"],
                weights[ple + "key_proj.weight"],
                b["ple_key"],
                rows=count,
            )
            _linear(
                graph,
                b["ple_embedding"],
                weights[ple + "value_proj.weight"],
                b["ple_value"],
                rows=count,
            )
            graph(
                "ple_gate",
                dict(
                    r=count,
                    groups=config.hc_count,
                    width=config.width,
                    eps=config.epsilon,
                ),
                b["ple_key"],
                b["ple_value"],
                hyper,
                weights[ple + "norm_key.weight"],
                weights[ple + "norm_query.weight"],
                weights[ple + "norm_conv.weight"],
                b["ple_gated"],
                b["ple_conv_input"],
            )
            graph(
                "ple_conv",
                dict(
                    slots=rows,
                    chunk=chunk,
                    pool=max_requests,
                    width=config.hc_width,
                ),
                b["ple_conv_input"],
                weights[ple + "conv1d.weight"],
                b["ple_gated"],
                hyper,
                conv_state,
                mapping,
                lengths,
                hyper,
            )
        graph(
            "group_rms",
            dict(
                r=count,
                groups=config.hc_count,
                width=config.width,
                eps=config.epsilon,
            ),
            hyper,
            weights[root + "attn_hyper_connection.hc_norm.weight"],
            b["hyper_normed"],
        )
        _linear(
            graph,
            b["hyper_normed"],
            weights[
                root + "attn_hyper_connection.input_mix_weight_down_block_inject.weight"
            ],
            b["mix"],
            rows=count,
        )
        graph(
            "silu_scale",
            dict(
                r=count,
                width=config.hc_lowrank,
                scale=0.25,
                input_width=b["mix"].shape[1],
            ),
            b["mix"],
            b["hyper_low"],
        )
        _linear(
            graph,
            b["hyper_low"],
            weights[root + "attn_hyper_connection.input_mix_weight_up.weight"],
            b["hyper_up"],
            rows=count,
        )
        emit(
            "hyper_mix",
            dict(r=count, width=config.width, count=config.hc_count),
            normed=b["hyper_normed"],
            up=b["hyper_up"],
            out=b["normal"],
        )
        if kind == "linear_attention":
            prefix = root + "linear_attn."
            _linear(
                graph,
                b["normal"],
                weights[prefix + "in_proj_qkv.weight"],
                b["gdn_qkv"],
                rows=count,
            )
            _linear(
                graph,
                b["normal"],
                weights[prefix + "in_proj_z.weight"],
                b["gdn_z"],
                rows=count,
            )
            _linear(
                graph,
                b["normal"],
                weights[prefix + "in_proj_a.weight"],
                b["gdn_a"],
                rows=count,
            )
            _linear(
                graph,
                b["normal"],
                weights[prefix + "in_proj_b.weight"],
                b["gdn_b"],
                rows=count,
            )
            state, history = states[layer][:2]
            state_scales = states[layer][2] if recurrent_dtype == "int8" else None
            if prefill:
                graph(
                    "gdn_conv",
                    dict(slots=rows, chunk=chunk),
                    b["gdn_qkv"],
                    weights[prefix + "conv1d.weight"],
                    lengths,
                    history,
                    b["gdn_conv"],
                )
                graph(
                    "gdn_prepare",
                    dict(r=count),
                    b["gdn_conv"],
                    b["gdn_a"],
                    b["gdn_b"],
                    weights[prefix + "dt_bias"],
                    weights[prefix + "A_log"],
                    b["gdn_q"],
                    b["gdn_k"],
                    b["gdn_v"],
                    b["gdn_g"],
                    b["gdn_beta"],
                )
                if recurrent_dtype == "int8":
                    graph(
                        "qwen4_gdn_scan_int8",
                        dict(
                            slots=rows,
                            chunk=chunk,
                            pool=max_requests,
                            heads=config.value_heads,
                            key=config.key_dim,
                            value=config.value_dim,
                            state_dtype=recurrent_dtype,
                        ),
                        b["gdn_q"],
                        b["gdn_k"],
                        b["gdn_v"],
                        b["gdn_g"],
                        b["gdn_beta"],
                        mapping,
                        lengths,
                        state,
                        state_scales,
                        b["gdn_scan_out"],
                    )
                else:
                    graph(
                        "qwen4_gdn_scan",
                        dict(
                            slots=rows,
                            chunk=chunk,
                            pool=max_requests,
                            heads=config.value_heads,
                            key=config.key_dim,
                            value=config.value_dim,
                            **(
                                {"state_dtype": recurrent_dtype}
                                if recurrent_dtype != "float32"
                                else {}
                            ),
                        ),
                        b["gdn_q"],
                        b["gdn_k"],
                        b["gdn_v"],
                        b["gdn_g"],
                        b["gdn_beta"],
                        mapping,
                        lengths,
                        state,
                        b["gdn_scan_out"],
                    )
            else:
                graph(
                    "gdn_conv",
                    dict(r=count),
                    b["gdn_qkv"],
                    weights[prefix + "conv1d.weight"],
                    active,
                    history,
                    b["gdn_conv"],
                )
                graph(
                    "gdn_prepare",
                    dict(r=count),
                    b["gdn_conv"],
                    b["gdn_a"],
                    b["gdn_b"],
                    weights[prefix + "dt_bias"],
                    weights[prefix + "A_log"],
                    b["gdn_q"],
                    b["gdn_k"],
                    b["gdn_v"],
                    b["gdn_g"],
                    b["gdn_beta"],
                )
                if recurrent_dtype == "int8":
                    graph(
                        "gdn_mapped_recurrent_int8",
                        dict(
                            slots=count,
                            pool=max_requests,
                            heads=config.value_heads,
                            key=config.key_dim,
                            value=config.value_dim,
                            state_dtype=recurrent_dtype,
                        ),
                        b["gdn_q"],
                        b["gdn_k"],
                        b["gdn_v"],
                        b["gdn_g"],
                        b["gdn_beta"],
                        active,
                        state,
                        state_scales,
                        mapping,
                        b["gdn_scan_out"],
                    )
                else:
                    graph(
                        "gdn_mapped_recurrent",
                        dict(
                            slots=count,
                            pool=max_requests,
                            heads=config.value_heads,
                            key=config.key_dim,
                            value=config.value_dim,
                            state_dtype=recurrent_dtype,
                        ),
                        b["gdn_q"],
                        b["gdn_k"],
                        b["gdn_v"],
                        b["gdn_g"],
                        b["gdn_beta"],
                        active,
                        state,
                        mapping,
                        b["gdn_scan_out"],
                    )
            graph(
                "qwen4_gdn_norm",
                dict(
                    r=count,
                    heads=config.value_heads,
                    d=config.value_dim,
                    eps=config.epsilon,
                ),
                b["gdn_scan_out"],
                b["gdn_z"],
                weights[prefix + "norm.weight"],
                b["gdn_normal"],
            )
            _linear(
                graph,
                b["gdn_normal"],
                weights[prefix + "out_proj.weight"],
                b["ffn"],
                rows=count,
            )
        else:
            prefix = root + "self_attn."
            _linear(
                graph,
                b["normal"],
                weights[prefix + "q_proj.weight"],
                b["attq"],
                rows=count,
            )
            _linear(
                graph,
                b["normal"],
                weights[prefix + "k_proj.weight"],
                b["attk"],
                rows=count,
            )
            _linear(
                graph,
                b["normal"],
                weights[prefix + "v_proj.weight"],
                b["attv"],
                rows=count,
            )
            _linear(
                graph,
                b["normal"],
                weights[prefix + "indexer.index_qk_proj.weight"],
                b["qsa_index_projection"],
                rows=count,
            )
            if kv_dtype == "nvfp4":
                kc, vc, ks, vs, compressed, tail = states[layer]
            else:
                kc, vc, compressed, tail = states[layer]
                ks = vs = None
            graph(
                "attention_q",
                dict(
                    r=count,
                    eps=config.epsilon,
                    capacity=max_context,
                    theta=config.rope_theta,
                ),
                b["attq"],
                weights[prefix + "q_norm.weight"],
                position_rows,
                active,
                b["attq_normal"],
            )
            graph(
                "attention_kv",
                dict(
                    **(dict(slots=rows, chunk=chunk) if prefill else dict(r=count)),
                    eps=config.epsilon,
                    capacity=max_context,
                    theta=config.rope_theta,
                    **({"kv_dtype": "nvfp4"} if ks is not None else {}),
                ),
                b["attk"],
                b["attv"],
                weights[prefix + "k_norm.weight"],
                position_rows,
                active,
                kc,
                vc,
                *((ks, vs) if ks is not None else ()),
            )
            graph(
                "qsa_qk",
                dict(
                    r=count,
                    heads=config.indexer_heads,
                    dim=config.indexer_dim,
                    eps=config.epsilon,
                    theta=config.rope_theta,
                ),
                b["qsa_index_projection"],
                weights[prefix + "indexer.q_layernorm.weight"],
                position_rows,
                b["qsa_query"],
                b["qsa_key"],
            )
            graph(
                "qsa_compress",
                dict(
                    slots=rows,
                    chunk=chunk,
                    pool=max_requests,
                    groups=(max_context + 3) // 4,
                    ratio=config.indexer_ratio,
                    dim=config.indexer_dim,
                    eps=config.epsilon,
                    theta=config.rope_theta,
                ),
                b["qsa_key"],
                weights[prefix + "indexer.k_layernorm.weight"],
                positions,
                mapping,
                lengths,
                tail,
                compressed,
            )
            graph(
                "qsa_tail",
                dict(
                    slots=rows,
                    chunk=chunk,
                    pool=max_requests,
                    ratio=config.indexer_ratio,
                    dim=config.indexer_dim,
                ),
                b["qsa_key"],
                positions,
                mapping,
                lengths,
                tail,
            )
            if prefill and not sparse_prefill:
                graph(
                    "attention",
                    dict(
                        slots=rows,
                        chunk=chunk,
                        capacity=max_context,
                        **({"kv_dtype": "nvfp4"} if ks is not None else {}),
                    ),
                    b["attq_normal"],
                    kc,
                    vc,
                    *((ks, vs) if ks is not None else ()),
                    b["attq"],
                    positions,
                    lengths,
                    b["att_out"],
                )
            else:
                selection = dict(
                    slots=rows,
                    chunk=chunk,
                    pool=max_requests,
                    groups=(max_context + 3) // 4,
                    ratio=config.indexer_ratio,
                    budget=config.indexer_budget,
                    dim=config.indexer_dim,
                )
                graph(
                    "qsa_score",
                    selection,
                    b["qsa_query"],
                    compressed,
                    position_rows,
                    mapping,
                    lengths,
                    b["qsa_scores"],
                )
                graph(
                    "qsa_select_scores",
                    selection,
                    b["qsa_scores"],
                    position_rows,
                    mapping,
                    lengths,
                    b["qsa_indices"],
                )
                _qsa(
                    graph,
                    b,
                    kc,
                    vc,
                    ks,
                    vs,
                    mapping,
                    dict(
                        slots=rows,
                        chunk=chunk,
                        pool=max_requests,
                        capacity=max_context,
                        selected=config.indexer_budget + config.indexer_ratio - 1,
                    ),
                )
            _linear(
                graph,
                b["att_out"],
                weights[prefix + "o_proj.weight"],
                b["ffn"],
                rows=count,
            )
        graph(
            "hyper_update",
            dict(
                r=count,
                width=config.width,
                count=config.hc_count,
                injection_width=b["mix"].shape[1],
                injection_offset=config.hc_lowrank,
            ),
            hyper,
            b["ffn"],
            b["mix"],
            b["hyper"],
        )
        if snapshots:
            snapshots[f"layer.{layer}.attn"] = graph.buffer(
                f"snapshot.layer.{layer}.attn", (count, config.hc_width), "bfloat16"
            )
            graph(
                "hyper_repeat",
                dict(r=count, width=config.hc_width, count=1),
                b["hyper"],
                snapshots[f"layer.{layer}.attn"],
            )
        graph(
            "group_rms",
            dict(
                r=count,
                groups=config.hc_count,
                width=config.width,
                eps=config.epsilon,
            ),
            b["hyper"],
            weights[root + "mlp_hyper_connection.hc_norm.weight"],
            b["hyper_normed"],
        )
        _linear(
            graph,
            b["hyper_normed"],
            weights[
                root + "mlp_hyper_connection.input_mix_weight_down_block_inject.weight"
            ],
            b["mix"],
            rows=count,
        )
        graph(
            "silu_scale",
            dict(
                r=count,
                width=config.hc_lowrank,
                scale=0.25,
                input_width=b["mix"].shape[1],
            ),
            b["mix"],
            b["hyper_low"],
        )
        _linear(
            graph,
            b["hyper_low"],
            weights[root + "mlp_hyper_connection.input_mix_weight_up.weight"],
            b["hyper_up"],
            rows=count,
        )
        emit(
            "hyper_mix",
            dict(r=count, width=config.width, count=config.hc_count),
            normed=b["hyper_normed"],
            up=b["hyper_up"],
            out=b["normal"],
        )
        _moe(
            graph,
            b,
            {
                name.removeprefix(root): value
                for name, value in weights.items()
                if name.startswith(root + "mlp.")
            },
            config,
            rows=rows,
            chunk=chunk,
            count=count,
            prefill=prefill,
            emit=emit,
            cache=cache,
            fused_block=fused_block,
        )
        graph(
            "hyper_update",
            dict(
                r=count,
                width=config.width,
                count=config.hc_count,
                injection_width=b["mix"].shape[1],
                injection_offset=config.hc_lowrank,
            ),
            b["hyper"],
            b["ffn"],
            b["mix"],
            b["hyper"],
        )
        if snapshots:
            snapshots[f"layer.{layer}"] = graph.buffer(
                f"snapshot.layer.{layer}", (count, config.hc_width), "bfloat16"
            )
            graph(
                "hyper_repeat",
                dict(r=count, width=config.hc_width, count=1),
                b["hyper"],
                snapshots[f"layer.{layer}"],
            )
    graph(
        "group_rms",
        dict(
            r=count,
            groups=config.hc_count,
            width=config.width,
            eps=config.epsilon,
        ),
        b["hyper"],
        weights["model.language_model.hyper_connection_mixer.hc_norm.weight"],
        b["hyper_normed"],
    )
    _linear(
        graph,
        b["hyper_normed"],
        weights[
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
        ],
        b["hyper_down"],
        rows=count,
    )
    graph(
        "silu_scale",
        dict(r=count, width=config.hc_lowrank, scale=0.25),
        b["hyper_down"],
        b["hyper_low"],
    )
    _linear(
        graph,
        b["hyper_low"],
        weights[
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"
        ],
        b["hyper_up"],
        rows=count,
    )
    graph(
        "hyper_mix",
        dict(r=count, width=config.width, count=config.hc_count),
        b["hyper_normed"],
        b["hyper_up"],
        b["normal"],
    )
    if prefill:
        graph(
            "last_rows",
            dict(slots=rows, chunk=chunk, width=config.width),
            b["normal"],
            lengths,
            b["residual"],
        )
        head_input = b["residual"]
    else:
        head_input = b["normal"]
    logits = graph.buffer("logits", (rows, config.vocab), "float32")
    graph(
        "bf16_linear",
        dict(r=rows, k=config.width, o=config.vocab),
        head_input,
        weights["lm_head.weight"],
        logits,
    )
    prediction = graph.buffer("prediction", (rows,), "int32", role="output")
    graph(
        "argmax",
        dict(r=rows, vocab=config.vocab),
        logits,
        prediction,
        positions,
        head_active,
    )
    if prefill:
        graph(
            "advance",
            dict(slots=rows, chunk=chunk),
            positions,
            lengths,
            head_active,
        )
    reset = ["positions"]
    for layer, layer_states in states.items():
        if config.layers[layer] == "linear_attention":
            count = 3 if recurrent_dtype == "int8" else 2
            reset.extend(value.name for value in layer_states[:count])
        if layer + 1 in config.ple_layer_ids:
            reset.extend(value.name for value in layer_states[-2:])
    graph.bind_requests(
        inputs={
            "tokens": tokens.name,
            "mapping": mapping.name,
            "lengths": lengths.name,
            "head_active": head_active.name,
        },
        prediction=prediction.name,
        reset=reset,
        features={
            "hidden": b["normal"].name,
            "logits": logits.name,
            **{name: value.name for name, value in snapshots.items()},
        },
    )
    return graph
