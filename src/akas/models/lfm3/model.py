"""LFM3 composition over shared operations and the common request executor."""

import math

from akas.models.definition import Composition, Definition
from akas.models.lfm3.weights import LFM3Checkpoint, rotary_parameters


def compose(
    checkpoint,
    *,
    rows,
    chunk,
    max_requests,
    max_context,
    provider="cuda",
    phase=None,
    kv_dtype="float16",
    prefill_chunk=512,
    optimized_attention=True,
    weight_arena=True,
    half_activations=False,
    q4_layout="raw",
    q8_ffn=False,
    q8_projections=False,
    fused_sandwich=False,
    fused_q8_ffn=False,
    activation_quantization=None,
    decode_splits=32,
    sliding_splits=4,
    ring_power_of_two=False,
    fused_rotary_norm=False,
    fused_attention_gate=False,
    cooperative_decode_attention=False,
    auxiliary_layers=(),
    exact_multirow=False,
    tree_verify=False,
    int8_verify=False,
    residual_layers=0,
    residual_projections=None,
    residual_output_width=16,
    residual_head=False,
    residual_planes=2,
    verify_fp32_accumulation=False,
    verify_fp32_scales=False,
    verify_vocab_ids=None,
    certificate=None,
    certificate_seed=0,
    certificate_top_k=64,
    certificate_top_p=0.95,
    sampler=False,
    sampler_temperature=0.1,
    sampler_top_k=50,
    sampler_penalty=1.1,
    sampler_seed=0,
    sampler_history=64,
    ffn_tile_m=128,
    ffn_tile_k=64,
):
    from dataclasses import replace
    from akas.graph import Graph

    provider = "webgpu" if provider == "hip" else provider
    c = checkpoint.config
    if q8_ffn and (checkpoint.gguf is None or not half_activations):
        raise ValueError("Q8 FFN prefill requires GGUF and half_activations")
    if q8_projections and not q8_ffn:
        raise ValueError("Q8 projections require Q8 FFN prefill")
    if fused_q8_ffn and not q8_ffn:
        raise ValueError("Fused Q8 FFN requires Q8 FFN prefill")
    if provider not in ("cuda", "webgpu") or kv_dtype != "float16":
        raise ValueError("LFM3 requires CUDA or WebGPU and float16 KV")
    if provider == "webgpu" and (half_activations or q8_ffn):
        raise ValueError(
            "LFM3 WebGPU requires floating graph activations; use activation_quantization for prefill"
        )
    if activation_quantization is not None and (
        provider != "webgpu" or activation_quantization not in ("mixed", "half", "q16")
    ):
        raise ValueError(
            "LFM3 activation arithmetic requires WebGPU and mixed, half or q16"
        )
    if any(
        type(n) is not int or n < 1 or n > 512 or n & (n - 1)
        for n in (decode_splits, sliding_splits)
    ):
        raise ValueError("attention splits must be powers of two up to 512")
    if type(ring_power_of_two) is not bool:
        raise ValueError("ring_power_of_two must be a boolean")
    if type(exact_multirow) is not bool:
        raise ValueError("exact_multirow must be a boolean")
    if type(tree_verify) is not bool:
        raise ValueError("tree_verify must be a boolean")
    if type(int8_verify) is not bool:
        raise ValueError("int8_verify must be a boolean")
    if type(residual_layers) is not int or residual_layers < 0:
        raise ValueError("residual_layers must be a non-negative integer")
    if residual_projections is not None and (
        not isinstance(residual_projections, (tuple, list))
        or not all(isinstance(value, str) and value for value in residual_projections)
    ):
        raise ValueError("residual_projections must be names or name fragments")
    if residual_output_width not in (4, 8, 16):
        raise ValueError("residual_output_width must be 4, 8, or 16")
    if residual_planes not in (2, 3):
        raise ValueError("residual_planes must be 2 or 3")
    if residual_planes == 3 and not verify_fp32_accumulation:
        raise ValueError("three-plane residuals require FP32 accumulation")
    if type(residual_head) is not bool:
        raise ValueError("residual_head must be a boolean")
    if type(verify_fp32_accumulation) is not bool:
        raise ValueError("verify_fp32_accumulation must be a boolean")
    if type(verify_fp32_scales) is not bool:
        raise ValueError("verify_fp32_scales must be a boolean")
    if verify_vocab_ids is not None:
        if not int8_verify:
            raise ValueError(
                "compact verification vocabulary requires INT8 verification"
            )
        if (
            not isinstance(verify_vocab_ids, (list, tuple))
            or not verify_vocab_ids
            or any(type(i) is not int or not 0 <= i < c.vocab for i in verify_vocab_ids)
            or len(verify_vocab_ids) % 32
            or len(set(verify_vocab_ids)) != len(verify_vocab_ids)
        ):
            raise ValueError("verify_vocab_ids must be distinct valid token ids")
        verify_vocab_ids = tuple(verify_vocab_ids)
    if certificate not in (None, "ze", "mze"):
        raise ValueError("certificate must be None, 'ze', or 'mze'")
    if certificate is not None:
        if verify_vocab_ids is not None:
            raise ValueError(
                "certificate verification requires the full vocabulary head"
            )
        if phase == "verify_tree" and chunk < 2:
            raise ValueError("certificate verification requires a tree chunk")
        if type(certificate_seed) is not int:
            raise ValueError("certificate seed must be an integer")
        if type(certificate_top_k) is not int or not 1 <= certificate_top_k <= c.vocab:
            raise ValueError("certificate top-k must be within the vocabulary")
        if (
            isinstance(certificate_top_p, bool)
            or not isinstance(certificate_top_p, (int, float))
            or not 0 < float(certificate_top_p) <= 1
        ):
            raise ValueError("certificate top-p must be in (0, 1]")
    if type(sampler) is not bool:
        raise ValueError("sampler must be a boolean")
    if sampler:
        if phase not in (None, "decode", "prefill", "verify", "verify_tree"):
            raise ValueError("the sampler is only valid for token phases")
        if (
            isinstance(sampler_temperature, bool)
            or not isinstance(sampler_temperature, (int, float))
            or not math.isfinite(sampler_temperature)
            or sampler_temperature < 0
        ):
            raise ValueError("sampler temperature must be finite and non-negative")
        if type(sampler_top_k) is not int or not 1 <= sampler_top_k <= 128:
            raise ValueError("sampler top-k must be within 128")
        if (
            isinstance(sampler_penalty, bool)
            or not isinstance(sampler_penalty, (int, float))
            or not math.isfinite(sampler_penalty)
            or sampler_penalty <= 0
        ):
            raise ValueError("sampler repetition penalty must be finite and positive")
        if type(sampler_seed) is not int:
            raise ValueError("sampler seed must be an integer")
        if type(sampler_history) is not int or not 1 <= sampler_history <= 1024:
            raise ValueError("sampler history must be within 1024")
        if certificate is not None and sampler_top_k != certificate_top_k:
            raise ValueError("certificate top-k must match the tree sampler")
    if int8_verify and q4_layout not in ("planar8", "planar16"):
        raise ValueError("INT8 verification requires planar8 or planar16 Q4_0 weights")
    if fused_rotary_norm and provider != "webgpu":
        raise ValueError("fused rotary normalization requires WebGPU")
    if fused_attention_gate and provider != "webgpu":
        raise ValueError("fused attention gate requires WebGPU")
    if cooperative_decode_attention and provider != "webgpu":
        raise ValueError("cooperative decode attention requires WebGPU")
    if any(
        type(i) is not int or not 0 <= i < len(c.layers) for i in auxiliary_layers
    ) or len(set(auxiliary_layers)) != len(auxiliary_layers):
        raise ValueError("LFM3 auxiliary layers must be distinct valid layer indices")
    if (
        phase not in (None, "decode", "prefill", "verify", "verify_tree")
        or not 1 <= rows <= max_requests
        or not 1 <= chunk <= max_context <= c.max_context
        or chunk > prefill_chunk
    ):
        raise ValueError("invalid LFM3 request geometry or phase")
    if ffn_tile_m not in (32, 64, 128, 256) or ffn_tile_k not in (32, 64, 128, 256):
        raise ValueError("invalid LFM3 paired projection tile")
    g = Graph(
        contract="reference",
        phase=phase if phase in ("verify", "verify_tree") else "forward",
    )
    b, w = rows * chunk, c.width
    weights = checkpoint.graph_weights(g, provider=provider, q4_layout=q4_layout)
    head_name = "token_embd.weight.q6k32"
    compact_vocab = c.vocab if verify_vocab_ids is None else len(verify_vocab_ids)
    if int8_verify:
        if verify_vocab_ids is not None:
            head_name += ".compact"
            weights.buffers["verify_vocab_ids"] = g.buffer(
                "verify_vocab_ids", (compact_vocab,), "int32", role="weight"
            )
        weights.buffers[head_name] = g.buffer(
            head_name,
            (compact_vocab * (w // 256) * 53,),
            "uint32",
            role="weight",
        )
    stride = min(1024, max_context)
    blocks = (max_context + stride - 1) // stride
    tables = {}
    for i, key in enumerate(rotary_parameters(c)):
        tables[key] = (
            g.buffer(f"rope.{i}.fine", (stride, key[1]), "float32", role="weight"),
            g.buffer(f"rope.{i}.coarse", (blocks, key[1]), "float32", role="weight"),
        )
    tokens = g.buffer("tokens", (rows,), "int32", role="input")
    pos = g.buffer("positions", (max_requests,), "int32", role="state")
    active = g.buffer("active", (rows,), "int32", role="input")
    mapping = g.buffer("mapping", (rows,), "int32", role="input")
    tree_parent = tree_accepted = tree_depth = None
    if phase == "verify_tree":
        if not tree_verify:
            raise ValueError("tree verification must be enabled for this phase")
        if chunk > 16:
            raise ValueError("DFlash2 tree verification supports at most 16 rows")
        tree_parent = g.buffer("tree_parent", (rows * chunk,), "int32", role="input")
        tree_accepted = g.buffer("tree_accepted", (rows,), "int32", role="input")
    source, row_pos, row_active = tokens, pos, active
    if chunk > 1:
        source = g.buffer("prefill_tokens", (b,), "int32", role="input")
        row_pos = g.buffer("row_positions", (b,), "int32")
        row_active = g.buffer("row_active", (b,), "int32")
        g("chunk_controls", dict(r=rows, chunk=chunk), pos, active, row_pos, row_active)
        if phase == "verify_tree":
            tree_depth = g.buffer("tree_depth_positions", (b,), "int32")
            g(
                "dflash_tree_positions",
                dict(rows=rows, chunk=chunk),
                pos,
                tree_parent,
                tree_depth,
            )

    narrow = (
        half_activations
        and checkpoint.gguf is not None
        and b >= 128
        and all(k % 512 == 0 for k in (w, c.ff, c.heads * c.head_dim))
    )

    def scratch(name, width, count=b, dtype="float32"):
        return g.buffer(name, (count * width,), dtype)

    half_inputs = {}
    quantized_inputs = {}
    terminal = f"blk.{len(c.layers) - 1}."

    def quantize_input(
        name,
        x,
        depth,
        count,
        *,
        packed_scale=False,
        block_major=None,
        residual=False,
    ):
        from akas.quantization import get

        if block_major is None:
            block_major = bool(packed_scale) and depth > 2048
        key = (x.name, bool(packed_scale), block_major, residual)
        if key not in quantized_inputs:
            storage = get("activations", "q8").storage((count, depth), provider="cuda")
            packed = g.buffer(name + ".q8", storage.values.shape, storage.values.dtype)
            scale, total = [
                g.buffer(name + suffix, spec.shape, spec.dtype)
                for suffix, spec in zip((".q8_scales", ".q8_sums"), storage.metadata)
            ]
            if packed_scale:
                packed_meta = g.buffer(
                    name + ".q8_packed_scales", (count * depth // 32,), "uint32"
                )
                fp16_buffer = g.buffer(
                    name + ".q8_fp16_scales", (count * depth // 32,), "float16"
                )
                g(
                    "quantize_q8_packed",
                    dict(
                        r=count,
                        k=depth,
                        input_dtype=x.dtype,
                        packed_outputs=True,
                        block_major=block_major,
                        blocks_per_warp=1,
                        quant_version=2,
                    ),
                    x,
                    packed,
                    scale,
                    total,
                    packed_meta,
                    fp16_buffer,
                )
                if residual:
                    residual_packed = g.buffer(
                        name + ".q8_residual",
                        storage.values.shape,
                        storage.values.dtype,
                    )
                    residual_scale, residual_total = [
                        g.buffer(name + ".q8_residual" + suffix, spec.shape, spec.dtype)
                        for suffix, spec in zip(("_scales", "_sums"), storage.metadata)
                    ]
                    residual_meta = g.buffer(
                        name + ".q8_residual_packed_scales",
                        (count * depth // 32,),
                        "uint32",
                    )
                    residual_fp16 = g.buffer(
                        name + ".q8_residual_fp16_scales",
                        (count * depth // 32,),
                        "float16",
                    )
                    g(
                        "quantize_q8_residual",
                        dict(
                            r=count,
                            k=depth,
                            block_major=block_major,
                        ),
                        x,
                        packed,
                        scale,
                        residual_packed,
                        residual_scale,
                        residual_total,
                        residual_meta,
                        residual_fp16,
                    )
                    if residual_planes == 3:
                        residual2_packed = g.buffer(
                            name + ".q8_residual2",
                            storage.values.shape,
                            storage.values.dtype,
                        )
                        residual2_scale, residual2_total = [
                            g.buffer(
                                name + ".q8_residual2" + suffix,
                                spec.shape,
                                spec.dtype,
                            )
                            for suffix, spec in zip(
                                ("_scales", "_sums"), storage.metadata
                            )
                        ]
                        residual2_meta = g.buffer(
                            name + ".q8_residual2_packed_scales",
                            (count * depth // 32,),
                            "uint32",
                        )
                        residual2_fp16 = g.buffer(
                            name + ".q8_residual2_fp16_scales",
                            (count * depth // 32,),
                            "float16",
                        )
                        g(
                            "quantize_q8_residual2",
                            dict(
                                r=count,
                                k=depth,
                                block_major=block_major,
                            ),
                            x,
                            packed,
                            scale,
                            residual_packed,
                            residual_scale,
                            residual2_packed,
                            residual2_scale,
                            residual2_total,
                            residual2_meta,
                            residual2_fp16,
                        )
                        quantized_inputs[key] = (
                            packed,
                            packed_meta,
                            residual_packed,
                            residual_meta,
                            residual2_packed,
                            residual2_meta,
                            scale,
                            residual_scale,
                            residual2_scale,
                        )
                    else:
                        quantized_inputs[key] = (
                            packed,
                            packed_meta,
                            residual_packed,
                            residual_meta,
                            scale,
                            residual_scale,
                        )
                else:
                    quantized_inputs[key] = (packed, packed_meta, fp16_buffer, scale)
            else:
                g(
                    "quantize_q8",
                    dict(r=count, k=depth, input_dtype=x.dtype),
                    x,
                    packed,
                    scale,
                    total,
                )
                quantized_inputs[key] = packed, scale
        return quantized_inputs[key]

    def project(name, x, weight, k, o, count=b):
        tail = (
            c.layers[-1] == "conv"
            and name.startswith(terminal)
            and name != terminal + "projection"
        )
        use_int8 = (
            int8_verify
            and phase in ("verify", "verify_tree")
            and 2 <= count <= 16
            and weights.parameters(weight).get("type") in (2, 14)
        )
        out = scratch(name, o, count)
        if use_int8:
            weight_type = weights.parameters(weight).get("type")
            residual = False
            if weight_type == 14 and residual_head:
                residual = True
            elif weight_type == 2 and residual_layers and name.startswith("blk."):
                layer_index = int(name.split(".")[1])
                selected = not residual_projections or any(
                    fragment in name for fragment in residual_projections
                )
                residual = selected and layer_index >= len(c.layers) - residual_layers
            corrected = residual or (k, o) not in (
                (2048, 2048),
                (7680, 2048),
                (2048, 512),
            )
            block_major = (k, o) not in (
                (2048, 7680),
                (2048, 6144),
                (2048, 128000),
            ) and not (
                name == "logits" and verify_vocab_ids is not None and o == compact_vocab
            )
            if residual:
                if residual_planes == 3:
                    (
                        packed,
                        packed_meta,
                        residual_packed,
                        residual_meta,
                        residual2_packed,
                        residual2_meta,
                        fp32_scales,
                        residual_fp32_scales,
                        residual2_fp32_scales,
                    ) = quantize_input(
                        name,
                        x,
                        k,
                        count,
                        packed_scale=True,
                        block_major=block_major,
                        residual=True,
                    )
                else:
                    (
                        packed,
                        packed_meta,
                        residual_packed,
                        residual_meta,
                        fp32_scales,
                        residual_fp32_scales,
                    ) = quantize_input(
                        name,
                        x,
                        k,
                        count,
                        packed_scale=True,
                        block_major=block_major,
                        residual=True,
                    )
                if weight_type in (2, 14) and (
                    verify_fp32_accumulation or verify_fp32_scales
                ):
                    scale = fp32_scales
                    residual_scale = residual_fp32_scales
                    if residual_planes == 3:
                        residual2_scale = residual2_fp32_scales
                else:
                    scale = packed_meta
                    residual_scale = residual_meta
                    if residual_planes == 3:
                        residual2_scale = residual2_meta
            else:
                packed, packed_meta_value, fp16_scales, fp32_scales = quantize_input(
                    name,
                    x,
                    k,
                    count,
                    packed_scale=True,
                    block_major=block_major,
                    residual=False,
                )
                scale = (
                    fp32_scales
                    if verify_fp32_accumulation and weight_type == 2
                    else packed_meta_value
                    if corrected
                    else fp16_scales
                )
            parameters = dict(
                r=count,
                k=k,
                o=o,
                ggml=True,
                type=weight_type,
                signed_q8_input=True,
                output_dtype="float32",
                accumulation_version=16,
                fp32_accumulation=verify_fp32_accumulation,
                fp32_scales=verify_fp32_scales,
                residual_output_width=residual_output_width,
                residual_planes=residual_planes,
                weight_layout=weights.parameters(weight).get("weight_layout", "raw"),
                q8_correction=corrected,
            )
            if weight_type == 2:
                layout = weights.parameters(weight).get("weight_layout", "raw")
                width = (
                    int(layout[6:])
                    if layout.startswith("planar") and layout[6:].isdigit()
                    else 8
                )
                parameters.update(
                    q4_interleave=width,
                    q8_stripe=1 if block_major else 0,
                    q8_residual=residual,
                )
                weight_buffer = weights[weight]
            else:
                parameters.update(q6_interleave=32, q8_residual=residual)
                weight_buffer = weights[head_name]
            if residual:
                if residual_planes == 3:
                    g(
                        "linear",
                        parameters,
                        packed,
                        scale,
                        residual_packed,
                        residual_scale,
                        residual2_packed,
                        residual2_scale,
                        weight_buffer,
                        out,
                    )
                else:
                    g(
                        "linear",
                        parameters,
                        packed,
                        scale,
                        residual_packed,
                        residual_scale,
                        weight_buffer,
                        out,
                    )
            else:
                g("linear", parameters, packed, scale, weight_buffer, out)
            return out
        weight_alias = weight
        weight_parameters = weights.parameters(weight)
        if weight_parameters.get("weight_layout") in ("planar8", "planar16"):
            weight_alias = weight + ".raw"
            weight_parameters = weights.parameters(weight_alias)
        if weight in getattr(weights, "scales", {}):
            lhs = g.view(name + ".input_matrix", x, (count, k))
            matrix = g.view(name + ".output_matrix", out, (count, o))
            g(
                "quantized_linear",
                dict(
                    r=count,
                    k=k,
                    o=o,
                    weight_format="fp8",
                    weight_options={"scale_layout": "block"},
                ),
                lhs,
                weights[weight],
                weights.scales[weight],
                matrix,
            )
        else:
            # Preserve final-row pruning after the last convolution state write.
            tail = (
                c.layers[-1] == "conv"
                and name.startswith(terminal)
                and name != terminal + "projection"
            )
            if narrow and not tail and count >= 128 and x.dtype == "float32":
                if x.name not in half_inputs:
                    half = scratch(name + ".half_input", k, count, "float16")
                    g("linear_half_input", dict(r=count, k=k), x, half)
                    half_inputs[x.name] = half
                x = half_inputs[x.name]
            if (
                q8_ffn
                and narrow
                and not tail
                and count >= 128
                and (
                    weight.endswith("ffn_down.weight") or (q8_projections and o >= 512)
                )
                and weight_parameters.get("type") == 2
            ):
                packed, scale = quantize_input(name, x, k, count)
                g(
                    "q4_q8_linear",
                    dict(r=count, k=k, o=o, paired=False, **weight_parameters),
                    packed,
                    scale,
                    weights[weight_alias],
                    out,
                )
                return out
            tiling = {}
            if (
                count > 1
                and checkpoint.gguf is not None
                and weight_parameters.get("type") == 2
            ):
                if weight.endswith(("ffn_gate.weight", "ffn_up.weight")):
                    tiling = dict(
                        prefill_tile_m=min(count, ffn_tile_m),
                        prefill_tile_n=64,
                        prefill_tile_k=min(k, ffn_tile_k),
                        prefill_tile_threads=128,
                    )
                elif count >= 128 and k > w:
                    tiling = dict(
                        prefill_tile_m=64,
                        prefill_tile_n=128,
                        prefill_tile_k=64,
                        prefill_tile_stages=2,
                        prefill_tile_threads=128,
                    )
                elif count >= 128 and 32 < o <= 2048:
                    # Small output dimensions otherwise leave most SMs idle.
                    tiling = dict(
                        prefill_tile_m=32 if o < 1024 else 128,
                        prefill_tile_n=64,
                        prefill_tile_k=128,
                    )
            for wb, start, n in weights.matrix(weight_alias):
                g(
                    "linear",
                    dict(
                        r=count,
                        k=k,
                        o=n,
                        optimized=True,
                        short_packed=True,
                        tiled_packed=True,
                        vector_q8=True,
                        **(
                            {"exact_rows": True}
                            if exact_multirow
                            and phase in ("verify", "verify_tree")
                            and count > 1
                            else {}
                        ),
                        **({"input_dtype": "float16"} if x.dtype == "float16" else {}),
                        **weight_parameters,
                        **tiling,
                    ),
                    x,
                    wb,
                    out,
                )
        return out

    def norm(name, x, weight, count=b, width=w):
        half = (
            narrow
            and width == w
            and name.endswith((".normalized", ".ffn_normalized"))
            and name != terminal + "ffn_normalized"
        )
        out = scratch(name, width, count, "float16" if half else "float32")
        parameters = dict(
            r=count,
            c=width,
            eps=c.epsilon,
            **(
                dict(output_dtype="float16", algorithm="fragment", flat=True)
                if half
                else {}
            ),
        )
        if (
            not name.startswith(f"blk.{len(c.layers) - 1}.ffn_")
            and g.calls
            and g.calls[-1].kind == "add"
            and g.calls[-1].arguments[-1] == x.name
            and g.calls[-1].parameters == dict(r=count, c=width)
        ):
            addition = g.calls.pop()
            if (
                fused_sandwich
                and g.calls
                and g.calls[-1].kind == "rms"
                and g.calls[-1].arguments[-1] == addition.arguments[1]
                and g.calls[-1].parameters == dict(r=count, c=width, eps=c.epsilon)
            ):
                post = g.calls.pop()
                g(
                    "post_add_rms",
                    parameters,
                    post.arguments[0],
                    post.arguments[1],
                    addition.arguments[0],
                    weights[weight],
                    addition.arguments[2],
                    out,
                )
            else:
                g("add_rms", parameters, *addition.arguments, weights[weight], out)
        else:
            g("rms", parameters, x, weights[weight], out)
        return out

    def add(name, x, y):
        out = scratch(name, w)
        g("add", dict(r=b, c=w), x, y, out)
        return out

    hidden = scratch("hidden", w)
    for wb, start, n in weights.matrix("token_embd.weight"):
        g(
            "embedding",
            dict(r=b, c=w, v=n, start=start, **weights.parameters("token_embd.weight")),
            source,
            wb,
            hidden,
        )
    resets = ["positions"]
    for i, kind in enumerate(c.layers):
        p = f"blk.{i}."
        normal = norm(p + "normalized", hidden, p + "attn_norm.weight")
        if kind == "conv":
            projection = project(
                p + "projection", normal, p + "shortconv.in_proj.weight", w, 3 * w
            )
            state = g.buffer(
                p + "conv_state", (max_requests, c.conv - 1, w), "float32", role="state"
            )
            resets.append(state.name)
            mixed = scratch(p + "mixed", w)
            if phase in ("verify", "verify_tree"):
                journal = g.buffer(
                    p + "conv_journal",
                    (rows, chunk, c.conv - 1, w),
                    "float32",
                    role="journal",
                )
                if phase == "verify_tree":
                    g(
                        "dflash_conv_verify_tree",
                        dict(r=rows, c=w, length=c.conv, chunk=chunk),
                        x=projection,
                        w=weights[p + "shortconv.conv.weight"],
                        state=state,
                        journal=journal,
                        out=mixed,
                        parent=tree_parent,
                    )
                else:
                    g(
                        "conv_verify",
                        dict(r=rows, c=w, length=c.conv, chunk=chunk),
                        x=projection,
                        w=weights[p + "shortconv.conv.weight"],
                        state=state,
                        journal=journal,
                        out=mixed,
                        enabled=active,
                    )
            else:
                g(
                    "conv",
                    dict(r=rows, c=w, length=c.conv, chunk=chunk),
                    projection,
                    weights[p + "shortconv.conv.weight"],
                    state,
                    mixed,
                    active,
                )
            mixed = project(
                p + "operator_output", mixed, p + "shortconv.out_proj.weight", w, w
            )
        else:
            d, h, kh = c.head_dim, c.heads, c.kv_heads
            q = project(p + "q", normal, p + "attn_q.weight", w, h * d)
            k = project(p + "k", normal, p + "attn_k.weight", w, kh * d)
            v = project(p + "v_flat", normal, p + "attn_v.weight", w, kh * d)
            v = g.view(p + "v", v, (b, kh * d))
            fused_rotary = fused_rotary_norm and chunk == 1
            if not fused_rotary:
                q = norm(p + "qn", q, p + "attn_q_norm.weight", b * h, d)
                k = norm(p + "kn", k, p + "attn_k_norm.weight", b * kh, d)
            qr = g.buffer(p + "qr", (b, h * d), "float32")
            kr = g.buffer(p + "kr", (b, kh * d), "float32")
            for x, out, heads in () if fused_rotary else ((q, qr, h), (k, kr, kh)):
                g(
                    "rotary_compact",
                    dict(
                        r=b,
                        h=heads,
                        d=d,
                        theta=c.theta[i],
                        rotary=c.rotary[i],
                        full_head_pairs=True,
                        capacity=max_context,
                        stride=stride,
                        blocks=blocks,
                    ),
                    x,
                    out,
                    tree_depth if tree_depth is not None else row_pos,
                    *tables[c.theta[i], c.rotary[i]],
                )
            window = c.window if kind == "sliding_attention" else 0
            # Cache writes precede attention. Preserve every query's full window.
            capacity = (
                min(max_context, window + prefill_chunk) if window else max_context
            )
            if window and ring_power_of_two:
                capacity = min(max_context, 1 << (capacity - 1).bit_length())
            shape = (max_requests, kh, capacity, d)
            kc, vc = [
                g.buffer(p + n, shape, "float16", role="state") for n in ("kc", "vc")
            ]
            ap = dict(
                r=b, h=h, kh=kh, d=d, capacity=capacity, chunk=chunk, window=window
            )
            if fused_rotary:
                g(
                    "qk_norm_rotary_cache",
                    {
                        **ap,
                        "capacity": max_context,
                        "cache_capacity": capacity,
                        "theta": c.theta[i],
                        "rotary": c.rotary[i],
                        "full_head_pairs": True,
                        "eps": c.epsilon,
                        "stride": stride,
                        "blocks": blocks,
                    },
                    q,
                    k,
                    v,
                    weights[p + "attn_q_norm.weight"],
                    weights[p + "attn_k_norm.weight"],
                    qr,
                    kc,
                    vc,
                    row_pos,
                    row_active,
                    *tables[c.theta[i], c.rotary[i]],
                )
            else:
                g("window_cache", ap, kr, v, kc, vc, row_pos, row_active)
            splits = (sliding_splits if window else decode_splits) if chunk == 1 else 1
            ap["splits"] = splits
            if provider == "webgpu":
                ap.update(query_rows=4 if chunk > 1 else 1, key_rows=32)
            elif optimized_attention and chunk > 1:
                ap.update(query_rows=64, key_rows=32, contiguous=not window)
            parts = scratch(p + "attention_parts", h * splits * (d + 2))
            attended = scratch(p + "attended", h * d)
            if phase == "verify_tree":
                g(
                    "dflash_tree_attention",
                    dict(
                        rows=rows,
                        chunk=chunk,
                        h=h,
                        kh=kh,
                        d=d,
                        capacity=capacity,
                        window=window,
                        max_context=max_context,
                        tile_k=16,
                    ),
                    q=qr,
                    kc=kc,
                    vc=vc,
                    positions=row_pos,
                    depth_positions=tree_depth,
                    parent=tree_parent,
                    out=attended,
                )
            elif cooperative_decode_attention and chunk == 1 and not window:
                ap["key_rows"] = 64
                scores = scratch(p + "attention_scores", h * capacity)
                g("cooperative_scores", ap, qr, kc, row_pos, row_active, scores)
                g("cooperative_values", ap, scores, vc, row_pos, row_active, parts)
                if splits > 64:
                    merge_splits = splits // 32
                    reduced = scratch(
                        p + "attention_reduced", h * merge_splits * (d + 2)
                    )
                    g(
                        "cooperative_merge",
                        {**ap, "merge_splits": merge_splits},
                        parts,
                        reduced,
                    )
                    parts = reduced
                    ap = {**ap, "splits": merge_splits}
            else:
                g(
                    "window_grouped"
                    if optimized_attention and chunk == 1
                    else "window_attention",
                    ap,
                    qr,
                    kc,
                    vc,
                    row_pos,
                    row_active,
                    parts,
                )
            gated = scratch(p + "gated", h * d)
            gate_parameters = weights.parameters(p + "attn_gate.weight")
            if phase == "verify_tree":
                gate = project(
                    p + "attention_gate", normal, p + "attn_gate.weight", w, h
                )
                g("head_gate", dict(r=b, h=h, d=d), attended, gate, gated)
            elif (
                fused_attention_gate and chunk == 1 and gate_parameters.get("type") == 2
            ):
                g(
                    "projected_gate_merge",
                    {**ap, "k": w, **gate_parameters},
                    parts,
                    normal,
                    weights[p + "attn_gate.weight"],
                    gated,
                    row_active,
                )
            else:
                g("window_merge", ap, parts, attended, row_active)
                gate = project(
                    p + "attention_gate", normal, p + "attn_gate.weight", w, h
                )
                g("head_gate", dict(r=b, h=h, d=d), attended, gate, gated)
            mixed = project(
                p + "operator_output", gated, p + "attn_output.weight", h * d, w
            )
        if c.sandwich:
            mixed = norm(p + "post_operator", mixed, p + "post_attention_norm.weight")
        hidden = add(p + "residual", hidden, mixed)
        normal = norm(p + "ffn_normalized", hidden, p + "ffn_norm.weight")
        if (
            normal.dtype == "float16"
            and weights.parameters(p + "ffn_gate.weight").get("type") == 2
            and weights.parameters(p + "ffn_gate.weight")
            == weights.parameters(p + "ffn_up.weight")
        ):
            activated = scratch(p + "activated", c.ff, dtype="float16")
            parameters = dict(
                r=b,
                k=w,
                o=c.ff,
                optimized=True,
                tiled_packed=True,
                input_dtype="float16",
                output_dtype="float16",
                prefill_tile_m=min(b, ffn_tile_m),
                prefill_tile_n=64,
                prefill_tile_k=min(w, ffn_tile_k),
                prefill_tile_threads=128,
                **weights.parameters(p + "ffn_gate.weight"),
            )
            if q8_ffn:
                packed, scale = quantize_input(p + "ffn", normal, w, b)
                g(
                    "q4_q8_linear",
                    {**parameters, "paired": True},
                    packed,
                    scale,
                    weights[p + "ffn_gate.weight"],
                    weights[p + "ffn_up.weight"],
                    activated,
                )
            else:
                g(
                    "ffn",
                    parameters,
                    normal,
                    weights[p + "ffn_gate.weight"],
                    weights[p + "ffn_up.weight"],
                    activated,
                )
        else:
            gate = project(p + "gate", normal, p + "ffn_gate.weight", w, c.ff)
            up = project(p + "up", normal, p + "ffn_up.weight", w, c.ff)
            activated = scratch(p + "activated", c.ff)
            g("swiglu", dict(r=b, c=c.ff), gate, up, activated)
        mixed = project(p + "ffn_output", activated, p + "ffn_down.weight", c.ff, w)
        if c.sandwich:
            mixed = norm(p + "post_ffn", mixed, p + "post_ffw_norm.weight")
        hidden = add(p + "output", hidden, mixed)
    if i in auxiliary_layers:
        hidden = g.replace_buffer(hidden.name, role="output")
    if chunk > 1 and phase not in ("verify", "verify_tree"):
        last = scratch("last_hidden", w, rows)
        g("chunk_last", dict(r=rows, c=w, chunk=chunk), hidden, last, active)
        hidden = last
    head_rows = b if phase in ("verify", "verify_tree") else rows
    hidden = norm("normalized_output", hidden, "output_norm.weight", head_rows)
    head = "token_embd.weight" if c.tied else "output.weight"
    head_vocab = (
        compact_vocab
        if verify_vocab_ids is not None and phase in ("verify", "verify_tree")
        else c.vocab
    )
    logits = project("logits", hidden, head, w, head_vocab, head_rows)
    g.buffers["logits"] = replace(logits, role="output")
    head_logits = logits
    sampled = g.buffer("sampled", (head_rows,), "int32", role="output")
    sampler_tokens = None
    history_input = None
    history_state = None
    if sampler and phase == "verify_tree":
        history_input = g.buffer(
            "history", (rows, sampler_history), "int32", role="input"
        )
        adjusted = g.buffer("sampler_adjusted", (b * head_vocab,), "float32")
        sampler_tokens = (
            sampled
            if head_vocab == c.vocab
            else g.buffer("sampler_tokens", (head_rows,), "int32")
        )
        g(
            "dflash_sampler",
            dict(
                rows=rows,
                chunk=chunk,
                vocab=head_vocab,
                window=sampler_history,
                temperature=sampler_temperature,
                penalty=sampler_penalty,
                tree=True,
            ),
            logits,
            source,
            tree_parent,
            history_input,
            adjusted,
        )
        head_logits = adjusted
        if not certificate:
            sampler_top_ids = g.buffer("sampler_top_ids", (b * sampler_top_k,), "int32")
            sampler_top_values = g.buffer(
                "sampler_top_values", (b * sampler_top_k,), "float32"
            )
            sampler_top_mass = g.buffer("sampler_top_mass", (b,), "float32")
            g(
                "dflash_topk",
                dict(
                    rows=b,
                    vocab=head_vocab,
                    k=sampler_top_k,
                    topk_algorithm="shortlist",
                    topk_shortlist=4,
                    topk_threads=512,
                ),
                head_logits,
                sampler_top_ids,
                sampler_top_values,
                sampler_top_mass,
            )
            g(
                "dflash_gumbel",
                dict(
                    rows=b,
                    k=sampler_top_k,
                    seed=sampler_seed,
                    temperature=sampler_temperature,
                ),
                sampler_top_ids,
                sampler_top_values,
                tree_depth,
                sampler_tokens,
            )
    if sampler and phase == "decode":
        history_state = g.buffer(
            "history", (rows, sampler_history), "int32", role="state"
        )
        adjusted = g.buffer("sampler_adjusted", (b * head_vocab,), "float32")
        sampler_parents = g.buffer("sampler_parents", (rows,), "int32")
        g(
            "dflash_sampler",
            dict(
                rows=rows,
                chunk=1,
                vocab=head_vocab,
                window=sampler_history,
                temperature=sampler_temperature,
                penalty=sampler_penalty,
                tree=True,
            ),
            logits,
            tokens,
            sampler_parents,
            history_state,
            adjusted,
        )
        head_logits = adjusted
        sampler_top_ids = g.buffer("sampler_top_ids", (b * sampler_top_k,), "int32")
        sampler_top_values = g.buffer(
            "sampler_top_values", (b * sampler_top_k,), "float32"
        )
        sampler_top_mass = g.buffer("sampler_top_mass", (b,), "float32")
        g(
            "dflash_topk",
            dict(
                rows=b,
                vocab=head_vocab,
                k=sampler_top_k,
                topk_algorithm="shortlist",
                topk_shortlist=4,
                topk_threads=512,
            ),
            head_logits,
            sampler_top_ids,
            sampler_top_values,
            sampler_top_mass,
        )
        g(
            "dflash_gumbel_stateful",
            dict(
                rows=rows,
                k=sampler_top_k,
                seed=sampler_seed,
                temperature=sampler_temperature,
                position_rows=max_requests,
                window=sampler_history,
            ),
            sampler_top_ids,
            sampler_top_values,
            pos,
            history_state,
            sampled,
        )
    cert_limit = None
    if certificate and phase == "verify_tree":
        cert_limit = g.buffer("certificate_limit", (rows,), "int32", role="input")
        cert_top_ids = g.buffer(
            "certificate_top_ids", (b * certificate_top_k,), "int32"
        )
        cert_top_values = g.buffer(
            "certificate_top_values", (b * certificate_top_k,), "float32"
        )
        cert_top_mass = g.buffer("certificate_top_mass", (b,), "float32")
        g(
            "dflash_topk",
            dict(
                rows=b,
                vocab=head_vocab,
                k=certificate_top_k,
                topk_algorithm="shortlist",
                topk_shortlist=4,
                topk_threads=512,
            ),
            head_logits,
            cert_top_ids,
            cert_top_values,
            cert_top_mass,
        )
        cert_accepted = g.buffer(
            "certificate_accepted", (rows,), "int32", role="output"
        )
        cert_count = g.buffer("certificate_count", (rows,), "int32", role="output")
        cert_emitted = g.buffer(
            "certificate_emitted", (rows * chunk,), "int32", role="output"
        )
        g(
            "dflash_certificate",
            dict(
                rows=rows,
                chunk=chunk,
                vocab=head_vocab,
                mode=certificate,
                seed=certificate_seed,
                top_k=certificate_top_k,
                top_p=certificate_top_p,
            ),
            head_logits,
            source,
            tree_parent,
            tree_depth,
            cert_limit,
            cert_top_ids,
            cert_top_values,
            cert_accepted,
            cert_count,
            cert_emitted,
        )
    if sampler and phase in ("verify_tree", "decode"):
        if phase == "verify_tree" and head_vocab != c.vocab:
            g(
                "dflash_vocab_map",
                dict(rows=head_rows, vocab=head_vocab),
                sampler_tokens,
                weights.buffers["verify_vocab_ids"],
                sampled,
            )
    elif head_vocab == c.vocab:
        g(
            "argmax",
            dict(r=head_rows, c=head_vocab),
            head_logits,
            sampled,
            row_active if phase in ("verify", "verify_tree") else active,
        )
    else:
        compact_sampled = g.buffer("compact_sampled", (head_rows,), "int32")
        g(
            "argmax",
            dict(r=head_rows, c=head_vocab),
            head_logits,
            compact_sampled,
            row_active,
        )
        g(
            "dflash_vocab_map",
            dict(rows=head_rows, vocab=head_vocab),
            compact_sampled,
            weights.buffers["verify_vocab_ids"],
            sampled,
        )
    if phase not in ("verify", "verify_tree"):
        g("next_tokens", dict(r=rows), sampled, tokens)
        g(
            "advance",
            dict(r=rows, **({"chunk": chunk} if chunk > 1 else {})),
            pos,
            active,
        )
    request_inputs = {
        "tokens": source.name,
        "mapping": mapping.name,
        "lengths": active.name,
    }
    if phase == "verify_tree":
        request_inputs["tree_parent"] = tree_parent.name
        request_inputs["tree_accepted"] = tree_accepted.name
        if cert_limit is not None:
            request_inputs["certificate_limit"] = cert_limit.name
        if history_input is not None:
            request_inputs["history"] = history_input.name
    elif history_input is not None:
        request_inputs["history"] = history_input.name
    g.bind_requests(
        inputs=request_inputs,
        prediction="sampled",
        features={
            "logits": "logits",
            **{f"layer.{i}": f"blk.{i}.output" for i in auxiliary_layers},
        },
        prefill_features=tuple(f"layer.{i}" for i in auxiliary_layers),
        reset=resets + ([history_state.name] if history_state is not None else []),
    )
    from akas.compilation.rewrites import optimize

    g = optimize(g)
    if activation_quantization is not None and chunk > 1:
        from akas.compilation.quantization import q16_activations

        g = q16_activations(
            g,
            mixed=activation_quantization == "mixed" and b >= 128,
            half_only=activation_quantization == "half",
        )
    if fused_q8_ffn:
        from akas.graph import Call

        calls, i = [], 0
        while i < len(g.calls):
            call = g.calls[i]
            if (
                call.kind == "q4_q8_linear"
                and call.parameters.get("paired")
                and i + 1 < len(g.calls)
            ):
                following = g.calls[i + 1]
                if (
                    following.kind == "quantize_q8"
                    and following.arguments[0] == call.arguments[-1]
                ):
                    calls.append(
                        Call(
                            "q4_q8_ffn",
                            call.parameters,
                            (*call.arguments[:-1], *following.arguments[1:3]),
                        )
                    )
                    i += 2
                    continue
            calls.append(call)
            i += 1
        g.calls = calls
    for i in auxiliary_layers:
        g.replace_buffer(f"blk.{i}.output", role="output")
    commit = None
    if phase in ("verify", "verify_tree"):
        from akas.graph import Graph

        commit = Graph.from_metadata(g.metadata())
        commit.calls, commit.request = [], None
        if phase == "verify_tree":
            from akas.ops.dflash.definition import tree_commit

            tree_commit(g, commit, accepted="tree_accepted")
        else:
            from akas.ops.convolution.definition import commit_histories

            commit_histories(g, commit)
        commit(
            "advance",
            dict(r=rows, chunk=chunk),
            commit.buffers["positions"],
            commit.buffers["active"],
        )
    return Composition(g, commit)


class LFM3(Definition):
    checkpoint_architectures = ("lfm3",)
    checkpoint_type = LFM3Checkpoint
    model_defaults = {"kv_dtype": "float16", "prefill_chunk": 512}
    optimization_chunks = (512, 1024, 2048, 256, 128, 32, 1)
