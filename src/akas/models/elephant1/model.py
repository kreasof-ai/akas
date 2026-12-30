"""Elephant-1 composition: Qwen3.5 hybrid decoder with decision attention."""

from __future__ import annotations

from math import prod

from akas.models.definition import Composition, Definition
from akas.models.elephant1.config import Elephant1Config
from akas.models.elephant1.interface import SLOT_LABELS
from akas.models.elephant1.weights import Elephant1Checkpoint


def architecture(config, checkpoint):
    from akas.models.blocks import DecoderArchitecture, DecoderBlock

    blocks = []
    for index, kind in enumerate(config.layers):
        prefix = f"model.language_model.layers.{index}."
        blocks.append(
            DecoderBlock(
                index,
                prefix,
                kind,
                prefix
                + ("linear_attn." if kind == "linear_attention" else "self_attn."),
                "dense",
                prefix + "mlp.",
                prefix + "input_layernorm",
                prefix + "post_attention_layernorm",
            )
        )
    return DecoderArchitecture(
        tuple(blocks),
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    )


def _reindex(graph, x, shape, strides, offset, name):
    """Materialize a float32 strided view with the shared vision primitive."""
    out = graph.buffer(name, (prod(shape),), "float32")
    graph(
        "vision_reindex",
        dict(
            size=prod(x.shape),
            shape=tuple(shape),
            strides=tuple(strides),
            offset=offset,
        ),
        x.view((prod(x.shape),)),
        out,
    )
    return out.view(tuple(shape))


def _fp8_activation(graph, cache, x, name):
    """Dynamically quantize a row-major activation into 128-channel groups."""
    from akas.quantization import get

    if x.name not in cache:
        storage = get("activations", "fp8").storage(x.shape, provider="cuda")
        bits = graph.buffer(name + ".bits", storage.values.shape, storage.values.dtype)
        scales = graph.buffer(
            name + ".scales", storage.metadata[0].shape, storage.metadata[0].dtype
        )
        graph(
            "quantize",
            dict(r=x.shape[0], k=x.shape[-1], input_dtype=x.dtype),
            x=x,
            out=bits,
            scales=scales,
        )
        cache[x.name] = (bits, scales)
    return cache[x.name]


def _fp8_project(graph, cache, x, weight, scale, *, name, compact=False):
    rows, depth = x.shape
    columns = weight.shape[0]
    bits, activation_scales = _fp8_activation(graph, cache, x, name + ".activation")
    out = graph.buffer(name, (rows, columns), "bfloat16" if compact else "float32")
    graph(
        "fp8_linear",
        dict(r=rows, k=depth, o=columns, **({"bf16_output": True} if compact else {})),
        x=bits,
        w=weight,
        scales=scale,
        activation_scales=activation_scales,
        out=out,
    )
    return out


def _bf16_project(graph, x, weight, *, name, role="scratch"):
    rows, depth = x.shape
    columns = weight.shape[0]
    out = graph.buffer(name, (rows, columns), "float32", role=role)
    graph(
        "bf16_linear",
        dict(r=rows, k=depth, o=columns),
        x=x,
        w=weight,
        out=out,
    )
    return out


def _fp8_gated_delta(
    graph, x, weights, states, controls, *, config, prefix, cache, chunked
):
    """Elephant's chunked GDN with FP8 QKV/Z/O and BF16 gate coefficients."""
    rows = x.shape[0]
    common = controls["parameters"]
    slots, chunk = common["slots"], common["chunk"]
    fused = controls.get("fused_prefill", False)
    # These consumers round to BF16 before arithmetic. Round once on store
    # to avoid writing and reloading unused low bits of large intermediates.
    compact = fused and rows % 128 == 0
    storage = {"compact": True} if compact else {}
    qkv = _fp8_project(
        graph,
        cache,
        x,
        weights[prefix + "in_proj_qkv.weight"],
        weights[prefix + "in_proj_qkv.weight_scale_inv"],
        name=prefix + "qkv",
        compact=compact,
    )
    z = _fp8_project(
        graph,
        cache,
        x,
        weights[prefix + "in_proj_z.weight"],
        weights[prefix + "in_proj_z.weight_scale_inv"],
        name=prefix + "z",
        compact=compact,
    )
    a = _bf16_project(graph, x, weights[prefix + "in_proj_a.weight"], name=prefix + "a")
    b = _bf16_project(graph, x, weights[prefix + "in_proj_b.weight"], name=prefix + "b")
    matrix, history = states
    panel = "float16" if fused else "float32"
    q = graph.buffer(prefix + "q", (rows, config.value_heads, config.key_dim), panel)
    k = graph.buffer(prefix + "k", (rows, config.value_heads, config.key_dim), panel)
    v = graph.buffer(prefix + "v", (rows, config.value_heads, config.value_dim), panel)
    g = graph.buffer(prefix + "g", (rows, config.value_heads), "float32")
    beta = graph.buffer(prefix + "beta", (rows, config.value_heads), "float32")
    params = dict(
        r=rows,
        heads=config.value_heads,
        key_heads=config.key_heads,
        d=config.key_dim,
        channels=config.qkv_width,
    )
    gates = a, b, weights[prefix + "dt_bias"], weights[prefix + "A_log"]
    conv_inputs = qkv, weights[prefix + "conv1d.weight"], controls["lengths"]
    if fused:
        graph(
            "gdn_conv_prepare",
            dict(params, slots=slots, chunk=chunk, **storage),
            *conv_inputs,
            *gates,
            history,
            q,
            k,
            v,
            g,
            beta,
        )
    else:
        conv = graph.buffer(prefix + "convolved", (rows, config.qkv_width), "float32")
        graph(
            "gdn_conv",
            dict(slots=slots, chunk=chunk, tiled=True),
            *conv_inputs,
            history,
            conv,
        )
        graph("gdn_prepare", params, conv, *gates, q, k, v, g, beta)
    if not chunked:
        raise ValueError("Elephant-1 FP8 requires a chunked decision forward")
    tile = 32
    tiles = (chunk + tile - 1) // tile
    blocks = (slots, config.value_heads, tiles)
    factors = {}
    for name, shape, dtype in (
        ("incoming_key", (*blocks, tile, config.key_dim), "float16"),
        ("delta_value", (*blocks, tile, config.value_dim), "float16"),
        ("incoming_query", (*blocks, tile, config.key_dim), "float16"),
        ("outgoing_key", (*blocks, tile, config.key_dim), "float16"),
        ("causal", (*blocks, tile, tile), "float16"),
        ("decay", blocks, "float32"),
    ):
        factors[name] = graph.buffer(f"{prefix}{name}", shape, dtype)
    graph(
        "gdn_chunk_factors",
        dict(
            common,
            **({"panel_dtype": panel} if fused else {}),
            heads=config.value_heads,
            key=config.key_dim,
            value=config.value_dim,
            tile=tile,
        ),
        q,
        k,
        v,
        g,
        beta,
        controls["lengths"],
        *factors.values(),
    )
    recurrent = graph.buffer(
        prefix + "recurrent", (rows, config.value_heads, config.value_dim), z.dtype
    )
    graph(
        "gdn_chunk_recurrent",
        dict(
            common,
            **storage,
            heads=config.value_heads,
            key=config.key_dim,
            value=config.value_dim,
            tile=tile,
        ),
        *factors.values(),
        controls["mapping"],
        controls["lengths"],
        matrix,
        recurrent,
    )
    normalized = graph.buffer(
        prefix + "normalized", (rows, config.value_width), "bfloat16"
    )
    graph(
        "gdn_norm",
        dict(r=rows, eps=config.epsilon, **storage),
        recurrent,
        z,
        weights[prefix + "norm.weight"],
        normalized,
    )
    return _fp8_project(
        graph,
        cache,
        normalized,
        weights[prefix + "out_proj.weight"],
        weights[prefix + "out_proj.weight_scale_inv"],
        name=prefix + "output",
        compact=controls["compact_residual"],
    )


def _fp8_attention(
    graph, x, weights, states, controls, *, config, prefix, context, cache
):
    """Block-bidirectional full attention with FP8 QKV and output projections."""
    rows = x.shape[0]
    projected = _fp8_project(
        graph,
        cache,
        x,
        weights[prefix + "input.weight"],
        weights[prefix + "input.weight_scale_inv"],
        name=prefix + "projection",
    )
    query = graph.buffer(
        prefix + "query", (rows, config.heads, config.head_dim), "bfloat16"
    )
    attended = graph.buffer(
        prefix + "attended", (rows, config.heads * config.head_dim), "bfloat16"
    )
    parameters = dict(
        controls["parameters"],
        heads=config.heads,
        kv_heads=config.kv_heads,
        d=config.head_dim,
        capacity=context,
        eps=config.epsilon,
    )
    graph(
        "attention_qkv",
        dict(parameters, theta=config.theta, **controls.get("rotary", {})),
        projected,
        weights[prefix + "q_norm.weight"],
        weights[prefix + "k_norm.weight"],
        controls["mapping"],
        controls["flat_positions"],
        controls["active"],
        *states,
        query,
    )
    graph(
        "attention_block",
        dict(parameters, uniform_limit=True)
        if controls.get("fused_prefill")
        else parameters,
        query,
        *states,
        projected,
        controls["mapping"],
        controls["positions"],
        controls["lengths"],
        attended,
    )
    return _fp8_project(
        graph,
        cache,
        attended,
        weights[prefix + "o_proj.weight"],
        weights[prefix + "o_proj.weight_scale_inv"],
        name=prefix + "output",
        compact=controls["compact_residual"],
    )


def _vision_encoder(graph, weights, pixels, *, rows, image_size, config, fused=False):
    """Qwen3.5 vision tower for a fixed square image, in merge-block order."""
    v = config.vision
    patches = (image_size // v.patch) ** 2
    tokens = patches // (v.spatial_merge**2)
    if image_size % v.patch or (image_size // v.patch) % v.spatial_merge:
        raise ValueError("image size must cover whole vision patches and merge blocks")
    r = rows * patches
    merged = rows * tokens

    def linear(
        x,
        weight,
        bias,
        count,
        depth,
        width,
        name,
        *,
        use_bias=True,
        activation=None,
        residual=None,
    ):
        from akas.ops.linear.definition import project

        if x.dtype == "bfloat16":
            source = x
        else:
            source = graph.buffer(name + ".input", (count, depth), "bfloat16")
            graph("mtp_cast", dict(r=count, c=depth), x, source)
        if fused and count % 128 == 0 and width % 128 == 0 and depth % 64 == 0:
            if residual is not None:
                result = graph.buffer(name + ".result", (count, width), "float32")
                graph(
                    "vision_linear_residual",
                    dict(r=count, k=depth, o=width),
                    source,
                    weights[weight],
                    weights[bias],
                    residual,
                    result,
                )
                return result
            projected = _bf16_project(
                graph, source, weights[weight], name=name + ".projected"
            )
        else:
            projected = project(
                graph, source, weights[weight], width=depth, name=name + ".projected"
            )
        if activation is not None:
            out = graph.buffer(name + ".activated", (count, width), "bfloat16")
            graph(
                "vision_bias_gelu_bf16",
                dict(r=count, c=width, approximate=activation),
                projected,
                weights[bias],
                out,
            )
            return out
        if residual is not None:
            out = graph.buffer(name + ".residual", (count, width), "float32")
            graph(
                "vision_bias_add",
                dict(r=count, c=width),
                projected,
                weights[bias],
                residual,
                out,
            )
            return out
        if not use_bias:
            return projected
        out = graph.buffer(name + ".biased", (count, width), "float32")
        graph(
            "column_bias",
            dict(r=count, c=width),
            projected,
            weights[bias],
            out,
        )
        return out

    def add(x, y, count, width, name):
        out = graph.buffer(name, (count * width,), "float32")
        graph(
            "add",
            dict(r=count, c=width, input_dtype="float32"),
            x.view((count * width,)),
            y.view((count * width,)),
            out,
        )
        return out.view((count, width))

    from akas.ops.linear.definition import project

    patch_weight = weights["model.visual.patch_embed.proj.weight"].view(
        (v.width, v.patch_dim)
    )
    patch = project(graph, pixels, patch_weight, width=v.patch_dim, name="vision.patch")
    biased = graph.buffer("vision.patch_bias", (r, v.width), "float32")
    graph(
        "column_bias",
        dict(r=r, c=v.width),
        patch,
        weights["model.visual.patch_embed.proj.bias"],
        biased,
    )
    pos = _reindex(
        graph,
        weights["derived.vision.pos_embed"],
        (rows, patches, v.width),
        (0, v.width, 1),
        0,
        "vision.position",
    ).view((r, v.width))
    hidden = add(biased, pos, r, v.width, "vision.patch_embedded")

    cos = _reindex(
        graph,
        weights["derived.vision.cos"],
        (rows, patches, v.head_dim // 2),
        (0, v.head_dim // 2, 1),
        0,
        "vision.cos",
    ).view((r, v.head_dim // 2))
    sin = _reindex(
        graph,
        weights["derived.vision.sin"],
        (rows, patches, v.head_dim // 2),
        (0, v.head_dim // 2, 1),
        0,
        "vision.sin",
    ).view((r, v.head_dim // 2))

    norm_dtype = "bfloat16" if fused else "float32"
    norm_options = dict(r=r, c=v.width, eps=v.epsilon)
    if fused:
        norm_options["bf16_output"] = True
    for layer in range(v.depth):
        root = f"model.visual.blocks.{layer}."
        normal = graph.buffer(f"vision.{layer}.norm1", (r, v.width), norm_dtype)
        graph(
            "affine_layer_norm",
            norm_options,
            hidden,
            weights[root + "norm1.weight"],
            weights[root + "norm1.bias"],
            normal,
        )
        qkv = linear(
            normal,
            root + "attn.qkv.weight",
            root + "attn.qkv.bias",
            r,
            v.width,
            3 * v.width,
            f"vision.{layer}.qkv",
            use_bias=False,
        )
        query = graph.buffer(
            f"vision.{layer}.query", (r * v.heads * v.head_dim,), "bfloat16"
        )
        key = graph.buffer(
            f"vision.{layer}.key", (r * v.heads * v.head_dim,), "bfloat16"
        )
        value = graph.buffer(
            f"vision.{layer}.value", (r * v.heads * v.head_dim,), "bfloat16"
        )
        graph(
            "vision_qkv_rotary_bias",
            dict(r=r, heads=v.heads, d=v.head_dim),
            qkv,
            weights[root + "attn.qkv.bias"],
            cos,
            sin,
            query,
            key,
            value,
        )
        attended = graph.buffer(
            f"vision.{layer}.attended",
            (r * v.heads * v.head_dim,),
            "bfloat16",
        )
        graph(
            "vision_attention",
            dict(
                r=patches,
                rows=rows,
                heads=v.heads,
                d=v.head_dim,
                **({} if fused else dict(block_m=128, block_k=32, threads=128)),
                padded_depth=((v.head_dim + 15) // 16) * 16,
            ),
            query,
            key,
            value,
            attended,
        )
        attended = attended.view((r, v.width))
        hidden = linear(
            attended,
            root + "attn.proj.weight",
            root + "attn.proj.bias",
            r,
            v.width,
            v.width,
            f"vision.{layer}.attn_out",
            residual=hidden,
        )

        normal = graph.buffer(f"vision.{layer}.norm2", (r, v.width), norm_dtype)
        graph(
            "affine_layer_norm",
            norm_options,
            hidden,
            weights[root + "norm2.weight"],
            weights[root + "norm2.bias"],
            normal,
        )
        activated = linear(
            normal,
            root + "mlp.linear_fc1.weight",
            root + "mlp.linear_fc1.bias",
            r,
            v.width,
            v.intermediate,
            f"vision.{layer}.fc1",
            activation="tanh",
        )
        hidden = linear(
            activated,
            root + "mlp.linear_fc2.weight",
            root + "mlp.linear_fc2.bias",
            r,
            v.intermediate,
            v.width,
            f"vision.{layer}.fc2",
            residual=hidden,
        )

    # The merger normalizes each patch, then joins each 2x2 spatial block.
    normed = graph.buffer("vision.merger.norm", (r, v.width), norm_dtype)
    graph(
        "affine_layer_norm",
        norm_options,
        hidden,
        weights["model.visual.merger.norm.weight"],
        weights["model.visual.merger.norm.bias"],
        normed,
    )
    joined = normed.view((merged, v.merged_width))
    activated = linear(
        joined,
        "model.visual.merger.linear_fc1.weight",
        "model.visual.merger.linear_fc1.bias",
        merged,
        v.merged_width,
        v.merged_width,
        "vision.merger.fc1",
        activation="erf",
    )
    return linear(
        activated,
        "model.visual.merger.linear_fc2.weight",
        "model.visual.merger.linear_fc2.bias",
        merged,
        v.merged_width,
        v.out_width,
        "vision.merger.fc2",
    )


def _mlp_down(graph, x, weight, *, width, name):
    """MLP down projection with one K partition (faster for the 12288 width)."""
    rows, depth = x.shape
    columns = weight.shape[0]
    out = graph.buffer(name, (rows, columns), "float32")
    graph(
        "split_linear",
        dict(
            r=rows,
            k=depth,
            o=columns,
            m=128,
            n=64 if rows == 1152 else 128,
            bk=64,
            parts=1,
            threads=128,
        ),
        x,
        weight,
        out.view((rows, 1, columns)),
    )
    return out


def compose(
    checkpoint,
    *,
    rows,
    chunk,
    max_requests,
    max_context,
    provider="cuda",
    phase=None,
    multimodal=False,
    image_size=1024,
    kv_dtype="bfloat16",
    fp8=False,
    fused_prefill=False,
    compact_residual=False,
    shared_image=False,
    **model_options,
):
    """Declare one forward pass over a block-bidirectional decision prompt."""
    from types import SimpleNamespace

    from akas.graph import Graph
    from akas.memory.layouts import hybrid_state_specs

    if provider != "cuda":
        raise ValueError("Elephant-1 requires CUDA")
    if type(fp8) is not bool:
        raise TypeError("Elephant-1 fp8 option must be boolean")
    if type(fused_prefill) is not bool or type(compact_residual) is not bool:
        raise TypeError("fused_prefill and compact_residual must be boolean")
    if fp8 and chunk < 2:
        raise ValueError("Elephant-1 FP8 requires a chunked decision forward")
    if model_options:
        raise ValueError(f"unknown Elephant-1 options: {sorted(model_options)}")
    if kv_dtype != "bfloat16":
        raise ValueError("Elephant-1 uses BF16 KV storage")
    config = checkpoint.config
    if not isinstance(config, Elephant1Config):
        raise TypeError("Elephant-1 requires its own checkpoint configuration")
    patches = (image_size // config.vision.patch) ** 2
    image_tokens = patches // (config.vision.spatial_merge**2)
    if multimodal and not 0 < image_tokens < chunk:
        raise ValueError(
            "multimodal compilation requires image tokens plus text tokens"
        )
    graph = Graph(
        contract="block-fp8" if fp8 else "bf16",
        phase="prefill" if chunk > 1 else "decode",
    )
    commit = Graph(contract=graph.contract, phase=graph.phase)
    weights = {
        name: graph.buffer(name, shape, dtype, role="weight")
        for name, (shape, dtype) in checkpoint.storage_specs(
            branch="all" if multimodal else "text",
            multimodal=multimodal,
            image_size=image_size,
            fp8=fp8,
        ).items()
    }
    if type(shared_image) is not bool or (shared_image and not multimodal):
        raise ValueError("shared_image requires a multimodal program")
    image_rows = 1 if shared_image else rows
    pixels = None
    if multimodal:
        v = config.vision
        pixels = graph.buffer(
            "pixels",
            (image_rows * patches, v.patch_dim),
            "bfloat16",
            role="input",
        )
        for name, shape in (
            ("derived.vision.pos_embed", (patches, v.width)),
            ("derived.vision.cos", (patches, v.head_dim // 2)),
            ("derived.vision.sin", (patches, v.head_dim // 2)),
        ):
            weights[name] = graph.buffer(name, shape, "float32", role="weight")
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
            config, max_requests, max_context, kv_dtype=kv_dtype, provider=provider
        ).items()
    }
    owner = SimpleNamespace(
        config=config,
        weights=weights,
        capacity=max_requests,
        context=max_context,
        states=states,
        architecture=architecture(config, checkpoint),
    )
    from akas.ops.attention.definition import attend
    from akas.ops.gdn.definition import gated_delta
    from akas.ops.linear.definition import project
    from akas.ops.normalization.definition import normalize
    from akas.ops.vocabulary.definition import embed

    rows_tokens = rows * chunk
    inputs = {
        name: graph.buffer(
            name,
            (rows_tokens if name == "tokens" else rows,),
            "int32",
            role="input",
        )
        for name in ("tokens", "mapping", "position", "lengths")
    }
    flat_positions = graph.buffer("flat_position", (rows_tokens,), "int32")
    active = graph.buffer("active", (rows_tokens,), "int32")
    common = dict(slots=rows, chunk=chunk, pool=max_requests)
    graph(
        "controls",
        common,
        inputs["position"],
        inputs["lengths"],
        flat_positions,
        active,
    )
    controls = dict(
        parameters=common,
        fused_prefill=fused_prefill and fp8 and chunk % 16 == 0,
        # The block-FP8 add_rms contract rounds the projection to BF16
        # before adding it to the residual. Store that rounded input directly.
        compact_residual=compact_residual and fp8 and rows_tokens % 128 == 0,
        mapping=inputs["mapping"],
        positions=inputs["position"],
        lengths=inputs["lengths"],
        flat_positions=flat_positions,
        active=active,
    )
    limits = graph.buffer("attention_limits", (rows_tokens,), "int32")
    graph(
        "block_limits",
        dict(r=rows, chunk=chunk),
        inputs["position"],
        inputs["lengths"],
        limits,
    )

    if multimodal:
        if checkpoint.direct_head:
            controls["rotary"] = dict(
                image_grid=image_size // (v.patch * v.spatial_merge)
            )
        text = graph.buffer("text_embedding", (rows_tokens * config.width,), "float32")
        graph(
            "embedding_f32",
            dict(
                r=rows_tokens,
                c=config.width,
                vocab=config.vocab,
                v=config.vocab,
                weight_dtype="bfloat16",
            ),
            inputs["tokens"],
            weights[owner.architecture.embedding].view((config.vocab * config.width,)),
            text,
        )
        text_tokens = chunk - image_tokens
        text_part = _reindex(
            graph,
            text.view((rows_tokens, config.width)),
            (rows, text_tokens * config.width),
            (chunk * config.width, 1),
            image_tokens * config.width,
            "text_embedding_rows",
        )
        visual = _vision_encoder(
            graph,
            weights,
            pixels,
            rows=image_rows,
            image_size=image_size,
            config=config,
            fused=controls["fused_prefill"],
        )
        if image_rows != rows:
            visual = _reindex(
                graph,
                visual,
                (rows, image_tokens * config.width),
                (0, 1),
                0,
                "shared_visual_rows",
            )
        joined = graph.buffer(
            "multimodal_embedding", (rows, chunk * config.width), "float32"
        )
        graph(
            "vision_concat",
            dict(r=rows, a=image_tokens * config.width, b=text_tokens * config.width),
            visual.view((rows, image_tokens * config.width)),
            text_part,
            joined,
        )
        residual = graph.buffer("residual", (rows_tokens, config.width), "bfloat16")
        graph(
            "mtp_cast",
            dict(r=rows_tokens, c=config.width),
            joined.view((rows_tokens, config.width)),
            residual,
        )
    else:
        residual = graph.buffer("residual", (rows_tokens, config.width), "bfloat16")
        embed(
            graph,
            inputs["tokens"],
            weights[owner.architecture.embedding],
            residual,
            rows=rows_tokens,
            width=config.width,
            vocab=config.vocab,
        )

    previous = None
    fp8_cache = {}
    for block in owner.architecture.blocks:
        normal = normalize(
            graph,
            residual if previous is None else previous,
            weights[block.input_norm + ".weight"],
            epsilon=config.epsilon,
            name=block.prefix + "input_normal",
            residual=None if previous is None else residual,
            dtype="bfloat16",
        )
        if block.mixer == "linear_attention":
            if fp8:
                mixed = _fp8_gated_delta(
                    graph,
                    normal,
                    weights,
                    states[block.index],
                    controls,
                    config=config,
                    prefix=block.mixer_prefix,
                    cache=fp8_cache,
                    chunked=chunk > 1,
                )
            else:
                mixed = gated_delta(
                    graph,
                    normal,
                    weights,
                    states[block.index],
                    controls,
                    config=config,
                    prefix=block.mixer_prefix,
                    verify=False,
                    commit=commit,
                    dtype="bfloat16",
                    conv_kind="gdn_conv_tiled",
                    chunked=chunk > 1,
                )
        else:
            # Elephant's full-attention layers are block-bidirectional. The
            # attention limit repeats the block's last live token while rotary
            # and cache-write positions remain absolute.
            block_controls = dict(controls, positions=limits, lengths=active)
            if fp8:
                mixed = _fp8_attention(
                    graph,
                    normal,
                    weights,
                    states[block.index],
                    block_controls,
                    config=config,
                    prefix=block.mixer_prefix,
                    context=max_context,
                    cache=fp8_cache,
                )
            else:
                mixed = attend(
                    graph,
                    normal,
                    weights,
                    states[block.index],
                    block_controls,
                    config=config,
                    prefix=block.mixer_prefix,
                    context=max_context,
                    dtype="bfloat16",
                    attention_kind="attention_block",
                )
        normal = normalize(
            graph,
            mixed,
            weights[block.post_norm + ".weight"],
            epsilon=config.epsilon,
            name=block.prefix + "post_normal",
            residual=residual,
            dtype="bfloat16",
        )
        prefix = block.feed_forward_prefix
        fused_mlp = controls["fused_prefill"] and rows_tokens % 128 == 0
        if fused_mlp:
            bits, scales = _fp8_activation(
                graph, fp8_cache, normal, prefix + "activation"
            )
        elif fp8:
            gate = _fp8_project(
                graph,
                fp8_cache,
                normal,
                weights[prefix + "gate_proj.weight"],
                weights[prefix + "gate_proj.weight_scale_inv"],
                name=prefix + "gate",
            )
            up = _fp8_project(
                graph,
                fp8_cache,
                normal,
                weights[prefix + "up_proj.weight"],
                weights[prefix + "up_proj.weight_scale_inv"],
                name=prefix + "up",
            )
        else:
            projected = project(
                graph,
                normal,
                weights[prefix + "input.weight"],
                width=config.width,
                name=prefix + "projection",
            )
        activated = graph.buffer(
            prefix + "activated", (rows_tokens, config.intermediate), "bfloat16"
        )
        if fused_mlp:
            graph(
                "fp8_swiglu",
                dict(r=rows_tokens, k=config.width, o=config.intermediate),
                bits,
                weights[prefix + "gate_proj.weight"],
                weights[prefix + "up_proj.weight"],
                scales,
                weights[prefix + "gate_proj.weight_scale_inv"],
                weights[prefix + "up_proj.weight_scale_inv"],
                activated,
            )
        elif fp8:
            graph(
                "swiglu",
                dict(common, c=config.intermediate, r=rows_tokens, packed=False),
                gate,
                up,
                activated,
            )
        else:
            graph(
                "swiglu",
                dict(common, c=config.intermediate, r=rows_tokens, packed=True),
                projected,
                activated,
            )
        if fp8:
            previous = _fp8_project(
                graph,
                fp8_cache,
                activated,
                weights[prefix + "down_proj.weight"],
                weights[prefix + "down_proj.weight_scale_inv"],
                name=prefix + "output",
                compact=controls["compact_residual"],
            )
        else:
            previous = _mlp_down(
                graph,
                activated,
                weights[prefix + "down_proj.weight"],
                width=config.width,
                name=prefix + "output",
            )
    normal = normalize(
        graph,
        previous,
        weights[owner.architecture.final_norm],
        epsilon=config.epsilon,
        name="normal",
        residual=residual,
        role="output",
        dtype="bfloat16",
    )
    features = {"hidden": normal.name}
    head_input = graph.buffer("last", (rows, config.width), "bfloat16")
    graph(
        "last_rows",
        dict(common, c=config.width, width=config.width),
        normal,
        inputs["lengths"],
        head_input,
    )
    # Elephant-1 is a decision model, not a next-token generator. Its readout
    # is the softmax over the LM-head rows of the 256 answer-slot letters.
    slot_weight = weights[owner.architecture.head]
    if "derived.decision.slot_ids" in weights:
        slot_weight = graph.buffer(
            "decision.slot_weight", (len(SLOT_LABELS), config.width), "bfloat16"
        )
        graph(
            "embedding",
            dict(r=len(SLOT_LABELS), c=config.width, vocab=config.vocab),
            weights["derived.decision.slot_ids"],
            weights[owner.architecture.head],
            slot_weight,
        )
    if fp8:
        slot_logits = _bf16_project(
            graph,
            head_input,
            slot_weight,
            name="slot_logits",
            role="output",
        )
    else:
        slot_logits = project(
            graph,
            head_input,
            slot_weight,
            width=config.width,
            name="slot_logits",
            role="output",
        )
    graph.bind_requests(
        inputs={
            field: inputs[name].name
            for field, name in (
                ("tokens", "tokens"),
                ("mapping", "mapping"),
                ("positions", "position"),
                ("lengths", "lengths"),
            )
        },
        prediction=slot_logits.name,
        reset=[
            name
            for name in graph.buffers
            if name.startswith("state.")
            and config.layers[int(name.split(".")[1])] == "linear_attention"
        ],
        features=features,
    )
    return Composition(graph, commit)


class Elephant1(Definition):
    """Elephant-1 decision model (separate from the Qwen3.5 declaration)."""

    checkpoint_type = Elephant1Checkpoint
    checkpoint_architectures = ("elephant_1",)
    optimization_space = ()
    model_defaults = {
        "multimodal": False,
        "image_size": 1024,
        "kv_dtype": "bfloat16",
        "fp8": False,
    }

    @classmethod
    def decisions(cls, checkpoint, bundle, *, device=None, **options):
        """Open the compiled slot_lm readout as a text decision interface."""
        from akas.models.elephant1.interface import Elephant1Decision

        owned = device is None
        if device is None:
            import tensor

            device = tensor.Device(provider="cuda")
            device.__enter__()
        try:
            executor = cls(checkpoint, bundle, device, **options)
        except BaseException:
            if owned:
                device.__exit__(None, None, None)
            raise
        result = Elephant1Decision(executor, owned_device=device if owned else None)
        return result
