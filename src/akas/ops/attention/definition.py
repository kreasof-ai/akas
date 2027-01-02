"""Contracts and implementation choices for attention."""

from akas.kernels.spec import OutputABI
from akas.ops.attention.validation import VALIDATIONS as VALIDATIONS
from akas.ops.attention.validation import relative_cache_validation
from akas.ops.attention.validation import relative_prefill_validation
from akas.ops.attention.validation import relative_webgpu_validation
from akas.ops.attention.validation import full_attention_reference_flash_validation
from akas.ops.attention.validation import relative_controls_validation
from akas.kernels.spec import Implementation
from akas.quantization.kv import is_quantized


def cache_storage(p):
    from akas.memory.state import BufferSpec
    from akas.quantization.kv import get
    from akas.quantization.formats import Storage

    padding = p.get("cache_padding", 0)
    if type(padding) is not int or not 0 <= padding <= 4096 or padding % 32:
        raise ValueError("cache padding must be a bounded multiple of 32 tokens")
    if padding and p["kv_dtype"] not in ("float16", "float32"):
        raise ValueError("physical cache padding requires native floating storage")
    shape = (p["r"] // p.get("chunk", 1), p["kh"], p["capacity"] + padding, p["d"])
    if p["kv_dtype"] not in ("float16", "float32"):
        return get(p["kv_dtype"]).storage(shape, provider=p["provider"])
    return Storage(
        BufferSpec(shape, p["kv_dtype"]),
        (BufferSpec((*shape[:-1], 1), "float32"),),
        ("scales",),
    )


def fp8_decode_attention(ctx, block):
    from akas.quantization.kv import is_quantized

    prefix = block.mixer_prefix
    for name, dest in (("q", "attq"), ("k", "attk"), ("v", "attv")):
        ctx.fp8(prefix + name + "_proj", ctx.buffers["normal"], ctx.buffers[dest])
    kc, vc, *scales = ctx.executor.states[block.index]
    p = dict(
        r=ctx.rows,
        eps=ctx.executor.config.epsilon,
        capacity=ctx.executor.context,
        theta=ctx.executor.config.rope_theta,
    )
    ctx.emit(
        "attention_q",
        p,
        ctx.buffers["attq"],
        ctx.weights[prefix + "q_norm.weight"],
        ctx.buffers["positions"],
        ctx.buffers["active"],
        ctx.buffers["attq_normal"],
    )
    kv = (
        dict(kv_dtype=ctx.executor.kv_dtype)
        if is_quantized(ctx.executor.kv_dtype)
        else {}
    )
    ctx.emit(
        "attention_kv",
        dict(p, **kv),
        ctx.buffers["attk"],
        ctx.buffers["attv"],
        ctx.weights[prefix + "k_norm.weight"],
        ctx.buffers["positions"],
        ctx.buffers["active"],
        kc,
        vc,
        *scales,
    )
    ctx.emit(
        "attention_partial",
        dict(
            r=ctx.rows, capacity=ctx.executor.context, splits=ctx.executor.splits, **kv
        ),
        ctx.buffers["attq_normal"],
        kc,
        vc,
        *scales,
        ctx.buffers["positions"],
        ctx.buffers["active"],
        ctx.buffers["att_parts"],
        ctx.buffers["att_stats"],
    )
    ctx.emit(
        "attention_merge",
        dict(r=ctx.rows, splits=ctx.executor.splits),
        ctx.buffers["att_parts"],
        ctx.buffers["att_stats"],
        ctx.buffers["attq"],
        ctx.buffers["active"],
        ctx.buffers["att_out"],
    )
    ctx.fp8(prefix + "o_proj", ctx.buffers["att_out"], ctx.buffers["mixed"])


def fp8_prefill_attention(ctx, block):
    from akas.quantization.kv import is_quantized

    prefix = block.mixer_prefix
    for name, dest in (("q", "attq"), ("k", "attk"), ("v", "attv")):
        ctx.fp8(prefix + name + "_proj", "normal", dest)
    kc, vc, *scales = ctx.model.states[block.index]
    kv = dict(kv_dtype=ctx.model.kv_dtype) if is_quantized(ctx.model.kv_dtype) else {}
    cache = dict(ks=scales[0], vs=scales[1]) if scales else {}
    p = dict(
        r=ctx.rows,
        eps=ctx.model.config.epsilon,
        capacity=ctx.model.context,
        theta=ctx.model.config.rope_theta,
    )
    ctx.emit(
        "attention_q",
        p,
        projection=ctx.buffers["attq"],
        w=ctx.weights[prefix + "q_norm.weight"],
        positions=ctx.buffers["flat_positions"],
        active=ctx.buffers["flat_active"],
        q=ctx.buffers["attq_normal"],
    )
    p = dict(
        slots=ctx.slots,
        chunk=ctx.executor.chunk,
        capacity=ctx.model.context,
        eps=ctx.model.config.epsilon,
        theta=ctx.model.config.rope_theta,
        **kv,
    )
    ctx.emit(
        "attention_kv",
        p,
        projection=ctx.buffers["attk"],
        values=ctx.buffers["attv"],
        w=ctx.weights[prefix + "k_norm.weight"],
        positions=ctx.buffers["flat_positions"],
        active=ctx.buffers["flat_active"],
        kc=kc,
        vc=vc,
        **cache,
    )
    ctx.emit(
        "attention",
        dict(
            slots=ctx.slots, chunk=ctx.executor.chunk, capacity=ctx.model.context, **kv
        ),
        q=ctx.buffers["attq_normal"],
        kc=kc,
        vc=vc,
        **cache,
        projection=ctx.buffers["attq"],
        positions=ctx.model.buffers["positions"],
        lengths=ctx.buffers["lengths"],
        out=ctx.buffers["att_out"],
    )
    ctx.fp8(prefix + "o_proj", "att_out", "mixed")


def floating_attention(plan, p, q, kc, vc, ks, vs, out, positions, active):
    """Bind partitioned decode or tiled prefill through the floating cache ABI."""
    if p.get("optimized") and p.get("chunk", 1) == 1:
        p = {**p, "splits": p.get("splits", 16)}
        parts = plan.buffer(
            out.name + ".parts",
            (p["r"] * p["h"] * p["splits"] * (p["d"] + 2),),
            "float32",
        )
        plan("attention_partial", p, q, kc, vc, ks, vs, parts, positions, active)
        plan("attention_merge", p, parts, out, active)
    else:
        plan("attention", p, q, kc, vc, ks, vs, out, positions, active)


def _tile_copy_eligible(call):
    """Only the direct, unlifted FP16 grouped-query kernels have this ABI."""
    p = call.parameters
    if (
        call.bindings
        or call.label is not None
        or call.kind not in ("window_attention", "attention_partial")
        or not p.get("optimized")
        or p.get("kv_dtype") != "float16"
        or not p.get("unit_scales")
        or p.get("d") != 64
        or p.get("kh", 0) <= 0
        or p.get("h") != 4 * p["kh"]
        or p.get("splits", 0) <= 0
        or p.get("capacity", 0) <= 0
    ):
        return False
    common = {
        "r",
        "h",
        "kh",
        "d",
        "capacity",
        "kv_dtype",
        "unit_scales",
        "provider",
        "optimized",
        "splits",
    }
    if call.kind == "attention_partial":
        return len(call.arguments) == 8 and p["r"] == 1 and not p.keys() - common
    return (
        len(call.arguments) == 6
        and p.get("chunk") == p["r"]
        and p["r"] % 4 == 0
        and p.get("query_rows") == 4
        and p.get("key_rows") == 32
        and p.get("window") == 0
        and not p.keys() - common - {"chunk", "window", "query_rows", "key_rows"}
    )


def _groupable(call):
    from dataclasses import replace

    return call.kind.startswith("tile_") and _tile_copy_eligible(
        replace(call, kind=call.kind.removeprefix("tile_"))
    )


def _pipeline_widths(call):
    """Match the grouped KV copy exactly before changing its issue order."""
    from dataclasses import replace

    if call.kind not in ("grouped_window_attention", "grouped_attention_partial"):
        return ()
    original = call.kind.removeprefix("grouped_")
    p = dict(call.parameters)
    if p.pop("copy_mode", None) not in ("full", "bounded"):
        return ()
    if not _tile_copy_eligible(replace(call, kind=original, parameters=p)):
        return ()
    return (1, 2, 4) if original == "attention_partial" else (1, 2, 4, 8)


def bind_schedules(graph, settings, schedules, *, provider, target):
    if settings.get("fuse_rotary"):
        reductions = {}
        for call in graph.calls:
            if call.kind not in ("rms", "rope") or call.key in reductions:
                continue
            choice = schedules.select(
                call.kind, call.parameters, provider=provider, target=target
            )
            if call.kind == "rope":
                if choice == {"implementation": "attention.reference"}:
                    reductions[call.key] = "rope"
            elif choice == {"implementation": "normalization.kernel"}:
                reductions[call.key] = "serial-tree"
            elif (
                choice.get("implementation") == "normalization.webgpu.parallel-subgroup"
                and choice.keys() == {"implementation", "sg"}
                and type(choice["sg"]) is bool
            ):
                reductions[call.key] = "subgroup" if choice["sg"] else "parallel-tree"
        return {"tile_sources": reductions}
    if settings.get("pipeline_tiles"):
        widths = {}
        for call in graph.calls:
            choices = _pipeline_widths(call)
            if not choices:
                continue
            schedule = schedules.select(
                call.kind, call.parameters, provider=provider, target=target
            )
            width = schedule.get("copy_elements", 1)
            if (
                type(width) is int
                and width in choices
                and schedule.get("implementation") == "attention.hip." + call.kind
                and not schedule.keys() - {"implementation", "copy_elements"}
            ):
                widths[call.key] = width
        return {"tile_sources": widths}
    if settings.get("group_tile_loads"):
        modes = {}
        for call in graph.calls:
            if not _groupable(call):
                continue
            schedule = schedules.select(
                call.kind, call.parameters, provider=provider, target=target
            )
            mode = schedule.get("tile_loads")
            if mode in ("full", "bounded") and schedule == dict(
                implementation="attention.hip." + call.kind, tile_loads=mode
            ):
                modes[call.key] = mode
        return {"tile_sources": modes}
    if not settings.get("specialize_tiles"):
        return {}
    permitted = set()
    for call in graph.calls:
        if not _tile_copy_eligible(call):
            continue
        expected = (
            dict(implementation="attention.webgpu.channel_decode", key_rows=16)
            if call.kind == "attention_partial"
            else dict(implementation="attention.webgpu.window_attention")
        )
        if (
            schedules.select(
                call.kind, call.parameters, provider=provider, target=target
            )
            == expected
        ):
            permitted.add(call.key)
    return {"tile_sources": permitted}


def search_policies(graph, commit, *, provider, target):
    if graph.contract == "reference":
        tiles = (
            [{"specialize_tiles": True}]
            if provider == "hip" and any(_tile_copy_eligible(c) for c in graph.calls)
            else []
        )
        if provider == "hip" and any(_groupable(c) for c in graph.calls):
            tiles.append({"group_tile_loads": True})
        if (
            provider == "hip"
            and target == "gfx1031"
            and any(_pipeline_widths(c) for c in graph.calls)
        ):
            tiles.append({"pipeline_tiles": True})
        if (
            provider == "hip"
            and target == "gfx1031"
            and commit is None
            and any(
                c.kind == "rope" and c.parameters.get("d") == 64 for c in graph.calls
            )
        ):
            tiles.append({"fuse_rotary": True})
        if any(
            call.kind in ("attention", "attention_partial")
            and call.parameters.get("optimized")
            for call in graph.calls
        ):
            choices = [{"splits": count} for count in (32, 64, 128)]
            if provider == "cuda" and any(
                _can_stage_prefill(call) for call in graph.calls
            ):
                choices += [dict(choice, decoded_kv=True) for choice in choices]
            if (
                provider == "cuda"
                and target == "sm_89"
                and any(_can_pad_prefill(call) for call in graph.calls)
            ):
                choices += [
                    dict(choice, native_tail=True)
                    for choice in choices
                    if not choice.get("decoded_kv")
                ]
            if provider == "cuda" and target == "sm_90a":
                choices.insert(
                    0, {"decode_precision": "float16", "minimum_split_groups": 256}
                )
            return choices + tiles
        return tiles
    if (
        graph.contract != "block-fp8"
        or provider != "cuda"
        or not any(
            call.kind == "attention" and call.parameters.get("kv_dtype") == "fp8"
            for call in graph.calls
        )
    ):
        return []
    choices = [{"splits": count} for count in (2, 4, 8)]
    if target == "sm_90a":
        choices.append({"hopper": True, "decoded_kv": True, "splits": 2})
    return choices


def _can_pad_prefill(call):
    p = call.parameters
    return (
        call.kind == "attention"
        and p.get("optimized", False)
        and p.get("kv_dtype") == "float16"
        and p.get("unit_scales", False)
        and p.get("chunk", 1) >= 256
        and p.get("d") == 64
        and p.get("capacity", 0) >= 4096
        and p["capacity"] % 256 == 0
    )


def _pad_prefill(graph, call, workspaces):
    from dataclasses import replace
    from akas.graph import Call

    p = call.parameters
    slots, heads, capacity, depth = p["r"] // p["chunk"], p["kh"], p["capacity"], p["d"]
    fields = (
        dict(call.bindings)
        if call.bindings
        else dict(
            zip(
                ("q", "kc", "vc", "ks", "vs", "out", "positions", "enabled"),
                call.arguments,
            )
        )
    )
    shape = (slots, heads, capacity, depth)
    if shape not in workspaces:
        workspaces[shape] = graph.buffer(
            f"pipeline.attention.tail.{len(workspaces)}.lengths", (slots,), "int32"
        )
    lengths = workspaces[shape]
    extent = Call(
        "attention_cache_extent",
        dict(slots=slots, chunk=p["chunk"], capacity=capacity),
        (fields["positions"], fields["enabled"], lengths.name),
    )
    pad = Call(
        "attention_cache_pad",
        dict(slots=slots, heads=heads, capacity=capacity, d=depth),
        (fields["kc"], fields["vc"], lengths.name),
    )
    return extent, pad, replace(call, parameters={**p, "staged_kv": True})


def _cache_abi(p):
    return not any(
        p.get(mode) for mode in ("dense_prefill", "mixed_prefill", "staged_mixed")
    )


def _can_stage_prefill(call):
    """Limit full-cache materialization to compatible, amortized MMA chunks."""
    p = call.parameters
    eligible = (
        call.kind == "attention"
        and p.get("optimized", False)
        and p.get("kv_dtype") not in (None, "float16", "float32", "bfloat16")
        and p.get("chunk", 1) >= 256
        and p.get("d") == 64
        and p.get("capacity", 0) >= 4096
        and p["capacity"] % 512 == 0
    )
    if not eligible:
        return False
    if p["kv_dtype"] == "sealkv":
        return p.get("mixed_prefill", False) and p["chunk"] >= 512
    from akas.quantization.kv import get

    try:
        return get(p["kv_dtype"]).supports(
            "stage",
            (p["r"] // p["chunk"], p["kh"], p["capacity"], p["d"]),
            provider="cuda",
        )
    except ValueError:
        return False


def _stage_prefill(graph, call, workspaces):
    """Expose conversion to qualification/search and share temporary allocations."""
    from akas.graph import Call

    p = call.parameters
    slots, heads, capacity, depth = (
        p["r"] // p["chunk"],
        p["kh"],
        p["capacity"],
        p["d"],
    )
    if p.get("mixed_prefill"):
        # These are transient, row-local tiles, not a second persistent cache.
        # The current chunk must bypass the just-written ring and sealed payload.
        names = dict(call.bindings) or dict(
            zip(
                (
                    "q",
                    "keys",
                    "values",
                    "kc",
                    "vc",
                    "ks",
                    "vs",
                    "out",
                    "positions",
                    "enabled",
                ),
                call.arguments,
                strict=True,
            )
        )
        shape = (slots, heads, capacity, depth)
        key = ("mixed", shape)
        if key not in workspaces:
            prefix = f"pipeline.attention.mixed.{len(workspaces)}."
            workspaces[key] = tuple(
                graph.buffer(prefix + role, shape, "float16").name
                for role in ("keys", "values")
            )
        keys, values = workspaces[key]
        params = {k: v for k, v in p.items() if k != "mixed_prefill"}
        controls = (names["positions"], names["enabled"])
        return (
            Call(
                "sealkv_stage",
                params,
                (names["keys"], names["kc"], names["ks"], *controls, keys),
            ),
            Call(
                "sealkv_stage",
                params,
                (names["values"], names["vc"], names["vs"], *controls, values),
            ),
            Call(
                "attention",
                {**params, "staged_mixed": True},
                (names["q"], keys, values, *controls, names["out"]),
                label=call.label,
            ),
        )
    names = (
        dict(call.bindings)
        if call.bindings
        else dict(
            zip(
                ("q", "kc", "vc", "ks", "vs", "out", "positions", "enabled"),
                call.arguments,
            )
        )
    )
    if set(names) != {"q", "kc", "vc", "ks", "vs", "out", "positions", "enabled"}:
        raise ValueError("cache staging requires the floating attention ABI")
    shape = (slots, heads, capacity, depth)
    if shape not in workspaces:
        prefix = f"pipeline.attention.stage.{len(workspaces)}."
        workspaces[shape] = (
            graph.buffer(prefix + "lengths", (slots,), "int32"),
            graph.buffer(prefix + "keys", shape, "float16"),
            graph.buffer(prefix + "values", shape, "float16"),
            graph.buffer(prefix + "scales", (*shape[:-1], 1), "float32"),
        )
    lengths, keys, values, scales = workspaces[shape]
    extent = Call(
        "attention_cache_extent",
        dict(slots=slots, chunk=p["chunk"], capacity=capacity),
        (names["positions"], names["enabled"], lengths.name),
    )
    stage = Call(
        "kv_stage",
        dict(
            slots=slots,
            kv_heads=heads,
            capacity=capacity,
            d=depth,
            kv_dtype=p["kv_dtype"],
        ),
        tuple(names[name] for name in ("kc", "vc", "ks", "vs"))
        + (lengths.name, keys.name, values.name, scales.name),
    )
    attention = Call(
        "attention",
        {**p, "kv_dtype": "float16", "unit_scales": True, "staged_kv": True},
        (
            names["q"],
            keys.name,
            values.name,
            scales.name,
            scales.name,
            names["out"],
            names["positions"],
            names["enabled"],
        ),
        label=call.label,
    )
    return extent, stage, attention


def _rotary_pairs(graph, reductions):
    """Move the first rotation across an independent second normalization."""
    from collections import Counter
    from akas.graph import Call

    families = graph.storage_families()
    exposed = graph.exposed_buffers()
    uses = Counter(n for c in graph.calls for n in (*c.arguments, *c.bindings.values()))
    removed = set()
    result = []

    def pair(norm, rope):
        x, w, mid = norm.arguments
        source, out, positions = rope.arguments
        p = rope.parameters
        n = norm.parameters
        algorithm = "serial-tree" if reductions is None else reductions.get(norm.key)
        if (
            source != mid
            or mid in exposed
            or families[graph.storage_owner(mid)] != {mid}
            or uses[mid] != 2
            or not algorithm
            or (reductions is not None and rope.key not in reductions)
            or n.keys() != {"r", "c", "eps"}
            or p.keys() != {"r", "h", "d", "theta", "provider", "position_limit"}
            or p["provider"] != "webgpu"
            or p["d"] != 64
            or n["c"] != p["d"]
            or n["r"] != p["r"] * p["h"]
            or any(graph.buffers[v].role in ("state", "journal") for v in (x, w, out))
            # Each rotation only reads its position. No position update
            # or other state access is allowed in this interval.
            or graph.buffers[positions].role not in ("input", "state", "scratch")
            or any(graph.buffers[v].dtype != "float32" for v in (x, w, mid, out))
            or graph.buffers[x].shape != (n["r"] * 64,)
            or graph.buffers[w].shape != (64,)
            or graph.buffers[mid].shape != graph.buffers[x].shape
            or graph.buffers[out].shape != (p["r"], p["h"] * 64)
            or graph.buffers[positions].shape != (p["r"],)
            or graph.buffers[positions].dtype != "int32"
        ):
            return None
        return Call(
            "rms_rope",
            dict(p, eps=n["eps"], norm_algorithm=algorithm),
            (x, w, out, positions),
        )

    i = 0
    while i < len(graph.calls):
        size = 2 if i + 1 < len(graph.calls) and graph.calls[i + 1].kind == "rms" else 1
        group = graph.calls[i : i + 2 * size]
        if (
            [c.kind for c in group] == ["rms"] * size + ["rope"] * size
            and all(
                c.label is None and len(c.arguments) == 3 and not c.bindings
                for c in group
            )
            and group[size].arguments[2] == group[-1].arguments[2]
        ):
            ids = [graph.storage_owner(n) for c in group[:size] for n in c.arguments]
            ids.extend(graph.storage_owner(c.arguments[1]) for c in group[size:])
            ids.append(graph.storage_owner(group[size].arguments[2]))
            if len(set(ids)) == len(ids):
                pairs = [pair(group[j], group[j + size]) for j in range(size)]
                if all(pairs):
                    result.extend(pairs)
                    removed.update(c.arguments[-1] for c in group[:size])
                    i += 2 * size
                    continue
        result.append(graph.calls[i])
        i += 1
    graph.replace_calls(result)
    graph.retain_buffers(graph.buffers.keys() - removed)


def lower(graph, commit, settings, *, provider, target, tile_sources=None):
    from akas.graph import Call

    if "fuse_rotary" in settings:
        if (
            len(settings) != 1
            or type(settings["fuse_rotary"]) is not bool
            or provider != "hip"
            or target != "gfx1031"
            or graph.contract != "reference"
            or commit is not None
        ):
            raise ValueError(
                "tile rotary fusion requires a standalone gfx1031 HIP reference policy"
            )
        if settings["fuse_rotary"]:
            _rotary_pairs(graph, tile_sources)
        return graph, commit

    if "pipeline_tiles" in settings:
        from dataclasses import replace

        if (
            len(settings) != 1
            or type(settings["pipeline_tiles"]) is not bool
            or provider != "hip"
            or target != "gfx1031"
            or graph.contract != "reference"
        ):
            raise ValueError(
                "tile pipelining requires a standalone gfx1031 HIP reference policy"
            )
        if settings["pipeline_tiles"]:
            graph.replace_calls(
                replace(
                    c,
                    kind="pipelined_" + c.kind.removeprefix("grouped_"),
                    parameters=dict(
                        c.parameters,
                        copy_elements=tile_sources[c.key]
                        if tile_sources is not None
                        else 1,
                    ),
                )
                if _pipeline_widths(c)
                and (tile_sources is None or c.key in tile_sources)
                and len(set(map(graph.storage_owner, c.arguments))) == len(c.arguments)
                else c
                for c in graph.calls
            )
        return graph, commit

    if "group_tile_loads" in settings:
        from dataclasses import replace

        if (
            len(settings) != 1
            or type(settings["group_tile_loads"]) is not bool
            or provider != "hip"
            or graph.contract != "reference"
        ):
            raise ValueError("grouped loads require a standalone HIP reference policy")
        if settings["group_tile_loads"]:
            graph.replace_calls(
                replace(
                    c,
                    kind="grouped_" + c.kind.removeprefix("tile_"),
                    parameters=dict(
                        c.parameters,
                        copy_mode=tile_sources[c.key]
                        if tile_sources is not None
                        else "full",
                    ),
                )
                if _groupable(c)
                and (tile_sources is None or c.key in tile_sources)
                and len(set(map(graph.storage_owner, c.arguments))) == len(c.arguments)
                else c
                for c in graph.calls
            )
        return graph, commit

    if "specialize_tiles" in settings:
        from dataclasses import replace

        if (
            len(settings) != 1
            or type(settings["specialize_tiles"]) is not bool
            or provider != "hip"
            or graph.contract != "reference"
        ):
            raise ValueError(
                "tile specialization requires a standalone HIP reference policy"
            )
        if settings["specialize_tiles"]:
            graph.replace_calls(
                replace(c, kind="tile_" + c.kind)
                if _tile_copy_eligible(c)
                and (tile_sources is None or c.key in tile_sources)
                and len(set(map(graph.storage_owner, c.arguments))) == len(c.arguments)
                else c
                for c in graph.calls
            )
        return graph, commit

    allowed = {
        "splits",
        "decoded_kv",
        "hopper",
        "key_rows",
        "query_tokens",
        "pad_queries",
        "query_rows",
        "threads",
        "value_splits",
        "packed_loads",
        "native_tail",
        "adaptive_splits",
        "decode_precision",
        "minimum_split_groups",
    }
    if set(settings) - allowed:
        raise ValueError("unknown attention pipeline policy")
    if "adaptive_splits" in settings and graph.contract != "reference":
        raise ValueError("adaptive splits require the floating attention contract")
    if graph.contract == "reference":
        from dataclasses import replace

        if not settings or set(settings) - {
            "splits",
            "decoded_kv",
            "native_tail",
            "adaptive_splits",
            "decode_precision",
            "minimum_split_groups",
        }:
            raise ValueError("unknown floating attention policy")
        if "decode_precision" in settings and (
            provider != "cuda"
            or settings["decode_precision"] not in ("float32", "float16")
        ):
            raise ValueError("decode precision requires CUDA float32 or float16")
        minimum_groups = settings.get("minimum_split_groups")
        if minimum_groups is not None and (
            provider != "cuda" or type(minimum_groups) is not int or minimum_groups < 1
        ):
            raise ValueError(
                "attention minimum split groups requires a positive CUDA workgroup count"
            )
        if "splits" in settings and (
            type(settings["splits"]) is not int
            or settings["splits"] not in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
        ):
            raise ValueError(
                "floating attention policy requires a supported split count"
            )
        if "decoded_kv" in settings and type(settings["decoded_kv"]) is not bool:
            raise ValueError("decoded KV policy must be a boolean")
        if settings.get("decoded_kv") and provider != "cuda":
            raise ValueError("staged floating attention is currently qualified on CUDA")
        if "native_tail" in settings and type(settings["native_tail"]) is not bool:
            raise ValueError("native tail preparation must be a boolean")
        if settings.get("native_tail") and (provider != "cuda" or target != "sm_89"):
            raise ValueError("native tail attention currently requires CUDA sm_89")
        if (
            "adaptive_splits" in settings
            and type(settings["adaptive_splits"]) is not bool
        ):
            raise ValueError("adaptive attention splits must be a boolean")
        if settings.get("adaptive_splits") and provider not in ("webgpu", "hip"):
            raise ValueError(
                "adaptive floating attention currently requires WebGPU or HIP"
            )
        calls, workspaces, tails = [], {}, {}
        for call in graph.calls:
            if "decode_precision" in settings and call.kind == "attention_partial":
                call = replace(
                    call,
                    parameters={
                        **call.parameters,
                        "decode_precision": settings["decode_precision"],
                    },
                )
            if (
                ("splits" in settings or minimum_groups is not None)
                and call.kind
                in (
                    "attention_partial",
                    "attention_adaptive_partial",
                    "attention_merge",
                )
                and call.parameters.get("optimized")
            ):
                splits = settings.get("splits", call.parameters.get("splits", 16))
                if minimum_groups is not None:
                    groups = call.parameters["r"] * call.parameters["kh"]
                    needed = 1
                    while needed < splits and groups * needed < minimum_groups:
                        needed *= 2
                    splits = min(splits, needed)
                p = {**call.parameters, "splits": splits}
                if call.kind in ("attention_partial", "attention_adaptive_partial"):
                    name = (
                        call.bindings.get("out") if call.bindings else call.arguments[5]
                    )
                    buffer = graph.buffers[name]
                    if buffer.alias_of is not None:
                        raise ValueError(
                            "attention partition scratch cannot be an alias"
                        )
                    buffer = replace(
                        buffer, shape=(p["r"] * p["h"] * p["splits"] * 66,)
                    )
                    object.__setattr__(buffer, "_graph", graph)
                    graph.buffers[name] = buffer
                call = replace(call, parameters=p)
            if settings.get("adaptive_splits") and call.kind == "attention_partial":
                if not (
                    call.parameters.get("unit_scales")
                    and call.parameters["kv_dtype"] == "float16"
                ):
                    raise ValueError(
                        "adaptive floating attention requires unit-scale F16 KV"
                    )
                call = replace(call, kind="attention_adaptive_partial")
            if settings.get("decoded_kv") and _can_stage_prefill(call):
                calls.extend(_stage_prefill(graph, call, workspaces))
                continue
            if settings.get("native_tail") and _can_pad_prefill(call):
                calls.extend(_pad_prefill(graph, call, tails))
                continue
            calls.append(call)
        graph.calls = calls
        return graph, commit
    if graph.contract != "block-fp8":
        return (graph, commit)
    if provider != "cuda":
        raise ValueError("native attention pipelines require CUDA")
    if settings.get("hopper") and target != "sm_90a":
        raise ValueError("Hopper attention requires sm_90a")
    if settings.get("decoded_kv") and (not settings.get("hopper")):
        raise ValueError("decoded KV requires a compatible Hopper attention algorithm")
    splits = settings.get("splits", 1)
    if type(splits) is not int or splits <= 0:
        raise ValueError("attention splits must be positive")
    result = []
    for index, call in enumerate(graph.calls):
        if call.kind != "attention" or "slots" not in call.parameters:
            result.append(call)
            continue
        if call.parameters.get("kv_dtype") != "fp8":
            raise ValueError("this attention pipeline requires FP8 KV storage")
        names = (
            dict(call.bindings)
            if call.bindings
            else dict(
                zip(
                    (
                        "q",
                        "kc",
                        "vc",
                        "ks",
                        "vs",
                        "projection",
                        "positions",
                        "lengths",
                        "out",
                    ),
                    call.arguments,
                )
            )
        )
        required = {
            "q",
            "kc",
            "vc",
            "ks",
            "vs",
            "projection",
            "positions",
            "lengths",
            "out",
        }
        if names.keys() != required:
            raise ValueError("attention call does not match the native chunk ABI")
        slots, chunk, capacity = (
            call.parameters[name] for name in ("slots", "chunk", "capacity")
        )
        query = graph.buffers[names["q"]]
        cache = graph.buffers[names["kc"]]
        if query.shape != (slots * chunk, 16, 256) or cache.shape[1:] != (
            2,
            capacity,
            256,
        ):
            raise ValueError(
                "selected native attention requires 16/2 heads and width 256"
            )
        p = {**call.parameters, **settings, "splits": splits}
        prefix = f"pipeline.attention.{index}."
        if settings.get("decoded_kv"):
            if capacity % 128:
                raise ValueError("decoded KV capacity must be divisible by 128")
            decoded = [
                graph.buffer(prefix + field, (slots, 2, capacity, 256), "bfloat16")
                for field in ("decoded_k", "decoded_v")
            ]
            result.append(
                Call(
                    "attention_decode_workspace",
                    p,
                    tuple(
                        (
                            names[name]
                            for name in ("kc", "vc", "ks", "vs", "positions", "lengths")
                        )
                    )
                    + tuple((value.name for value in decoded)),
                )
            )
            names.update(kc=decoded[0].name, vc=decoded[1].name)
        if splits > 1:
            partial = graph.buffer(
                prefix + "parts", (slots, 2, splits, chunk * 8, 256), "float32"
            )
            stats = graph.buffer(
                prefix + "stats", (slots, 2, splits, chunk * 8, 2), "float32"
            )
            args = tuple((names[name] for name in ("q", "kc", "vc")))
            if not settings.get("decoded_kv"):
                args += tuple((names[name] for name in ("ks", "vs")))
            args += tuple((names[name] for name in ("positions", "lengths"))) + (
                partial.name,
                stats.name,
            )
            result.append(Call("attention_chunk_partial", p, args))
            active = graph.buffer(prefix + "active", (slots * chunk,), "int32")
            result.append(
                Call("attention_chunk_active", p, (names["lengths"], active.name))
            )
            result.append(
                Call(
                    "attention_chunk_merge",
                    p,
                    (
                        partial.name,
                        stats.name,
                        names["projection"],
                        active.name,
                        names["out"],
                    ),
                    label=call.label,
                )
            )
        elif settings.get("hopper"):
            args = tuple((names[name] for name in ("q", "kc", "vc")))
            if not settings.get("decoded_kv"):
                args += tuple((names[name] for name in ("ks", "vs")))
            args += tuple(
                (names[name] for name in ("projection", "positions", "lengths", "out"))
            )
            result.append(Call("attention_chunk_hopper", p, args, label=call.label))
        else:
            result.append(call)
    graph.calls = result
    return (graph, commit)


def projected_workspace(graph, rows, config, *, prefix="", splits=None, gated=True):
    """Scratch belongs to attention, independent of checkpoint weight storage."""
    heads, kv_heads, depth = (config.heads, config.kv_heads, config.head_dim)
    specs = {
        "attq": (rows, (2 if gated else 1) * heads * depth),
        "attk": (rows, kv_heads * depth),
        "attv": (rows, kv_heads * depth),
        "attq_normal": (rows, heads, depth),
        "att_out": (rows, heads * depth),
    }
    if splits is not None:
        specs.update(
            att_parts=(rows, kv_heads, splits, heads // kv_heads, depth),
            att_stats=(rows, kv_heads, splits, heads // kv_heads, 2),
        )
    return {
        name: graph.buffer(
            prefix + name,
            shape,
            "bfloat16" if name in ("attq_normal", "att_out") else "float32",
        )
        for name, shape in specs.items()
    }


def attend(
    graph,
    x,
    weights,
    states,
    controls,
    *,
    config,
    prefix,
    context,
    dtype="bfloat16",
    attention_kind="attention",
):
    """Compose packed Q/K/V projection and mapped causal attention."""
    from akas.ops.linear.definition import project

    rows, width = x.shape
    common = controls["parameters"]
    projected = project(
        graph,
        x,
        weights[prefix + "input.weight"],
        width=width,
        name=prefix + "projection",
    )
    query = graph.buffer(prefix + "query", (rows, config.heads, config.head_dim), dtype)
    attended = graph.buffer(
        prefix + "attended", (rows, config.heads * config.head_dim), dtype
    )
    parameters = dict(
        common,
        heads=config.heads,
        kv_heads=config.kv_heads,
        d=config.head_dim,
        capacity=context,
        eps=config.epsilon,
        **({"kv_dtype": "fp8"} if len(states) == 4 else {}),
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
        attention_kind,
        parameters,
        query,
        *states,
        projected,
        controls["mapping"],
        controls["positions"],
        controls["lengths"],
        attended,
    )
    return project(
        graph,
        attended,
        weights[prefix + "o_proj.weight"],
        width=width,
        name=prefix + "output",
    )


OUTPUT_ARGUMENTS = {
    "reference": {
        "rope": (1,),
        "rms_rope": (2,),
        "cache_write": (2, 3, 4, 5),
        "cache_write_pair": (2, 3, 4, 5),
        "cache_write_single": (1, 2),
        "attention_fp8": (5,),
        "attention_partial_fp8": (5,),
        "attention_merge_fp8": (1,),
        "attention": lambda call: (
            (7,) if call.parameters.get("mixed_prefill", False) else (5,)
        ),
        "attention_partial": (5,),
        "attention_adaptive_partial": (5,),
        "attention_merge": (1,),
        "attention_cache_extent": OutputABI((-1,), ("lengths",)),
        "sealkv_stage": OutputABI((-1,), ("out",)),
        "attention_cache_pad": OutputABI((0, 1), ("kc", "vc")),
        "rotary_pair": (2, 3),
        "rotary_cache_q8": (0, 1, 2, 3, 4),
    }
}
OUTPUT_ARGUMENTS["block-fp8"] = {
    "attention_decode_workspace": (-2, -1),
    "attention_chunk_active": (-1,),
    "attention_chunk_partial": (-2, -1),
    "attention_chunk_merge": (-1,),
    "attention_chunk_hopper": (-1,),
}
for _contract in ("bf16", "block-fp8"):
    OUTPUT_ARGUMENTS.setdefault(_contract, {}).update(
        {
            "attention_chunk_active": OutputABI((-1,), ("out",)),
            "attention_chunk_merge": OutputABI((-1,), ("out",)),
            "attention_chunk_hopper": OutputABI((-1,), ("out",)),
            "attention_chunk_partial": OutputABI((-2, -1), ("out", "stats")),
            "attention_decode_workspace": OutputABI(
                (-2, -1), ("decoded_k", "decoded_v")
            ),
        }
    )
OUTPUT_ARGUMENTS["bf16"]["attention_block"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["block-fp8"]["attention_block"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["bf16"].update(
    {
        "attention_qkv": lambda call: OutputABI(
            (6, 7, 8, 9, 10)
            if call.parameters.get("kv_dtype") == "fp8" or len(call.arguments) == 11
            else (6, 7, 8),
            ("kc", "vc", "ks", "vs", "q")
            if call.parameters.get("kv_dtype") == "fp8" or len(call.arguments) == 11
            else ("kc", "vc", "q"),
        ),
        "attention": OutputABI((-1,), ("out",)),
    }
)
OUTPUT_ARGUMENTS["block-fp8"].update(
    {
        "attention_qkv": OUTPUT_ARGUMENTS["bf16"]["attention_qkv"],
        "attention_q": OutputABI((-1,), ("q",)),
        "attention_partial": OutputABI((-2, -1), ("out", "stats")),
        "attention_merge": OutputABI((-1,), ("out",)),
        "attention": OutputABI((-1,), ("out",)),
    }
)
IMPLEMENTATIONS = (
    Implementation(
        "attention",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="prefill",
        priority=30,
        accepts=lambda p: is_quantized(p.get("kv_dtype", "bfloat16")),
        factory="quantized",
        name="attention.cuda.quantized",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="prefill",
        priority=35,
        accepts=lambda p: p.get("kv_dtype") == "nvfp4",
        factory="quantized_nvfp4",
        space=(("query_rows", (32, 64, 128)), ("key_rows", (32, 64))),
        name="attention.cuda.quantized:nvfp4",
    ),
    Implementation(
        "attention_kv",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="prefill",
        priority=30,
        accepts=lambda p: is_quantized(p.get("kv_dtype", "bfloat16")),
        factory="kv_quantized",
        name="attention.cuda.quantized",
    ),
    Implementation(
        "attention_partial",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="decode",
        priority=30,
        accepts=lambda p: is_quantized(p.get("kv_dtype", "bfloat16")),
        factory="partial_quantized",
        name="attention.cuda.quantized",
    ),
    Implementation(
        "attention_kv",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="decode",
        priority=30,
        accepts=lambda p: is_quantized(p.get("kv_dtype", "bfloat16")),
        factory="kv_quantized",
        name="attention.cuda.quantized",
    ),
    Implementation(
        "attention_partial",
        "akas.ops.attention.cuda",
        "packed",
        priority=20,
        factory="partitioned_flat",
        name="attention.cuda.packed",
    ),
    Implementation(
        "attention_grouped",
        "akas.ops.attention.cuda",
        "packed",
        priority=20,
        factory="grouped",
        name="attention.cuda.packed",
    ),
    Implementation(
        "attention_merge",
        "akas.ops.attention.cuda",
        "packed",
        priority=20,
        factory="merge_partitioned_flat",
        name="attention.cuda.packed",
    ),
    Implementation(
        "qkv",
        "akas.ops.attention.kernel",
        "packed-baseline",
        factory="prepare_flat",
        name="attention.cuda.packed_baseline",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.kernel",
        "packed-baseline",
        factory="attention_flat",
        name="attention.cuda.packed_baseline",
    ),
    Implementation(
        "qkv",
        "akas.ops.attention.kernel",
        "packed",
        priority=0,
        factory="prepare_flat",
        name="attention.cuda.packed_baseline",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.kernel",
        "packed",
        priority=0,
        factory="attention_flat",
        name="attention.cuda.packed_baseline",
    ),
    Implementation(
        "qkv",
        "akas.ops.attention.kernel",
        "packed",
        provider="webgpu",
        priority=0,
        factory="prepare_flat",
        name="attention.cuda.packed_baseline",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.kernel",
        "packed",
        provider="webgpu",
        priority=0,
        factory="attention_flat",
        name="attention.cuda.packed_baseline",
    ),
    Implementation(
        "attention_scores",
        "akas.ops.attention.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        factory="attention_scores",
        name="attention.webgpu.packed",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        factory="attention",
        name="attention.webgpu.packed",
    ),
    Implementation(
        "qkv",
        "akas.ops.attention.webgpu",
        "packed",
        provider="webgpu",
        priority=20,
        factory="qkv",
        name="attention.webgpu.packed",
    ),
    Implementation(
        "attention_qkv",
        "akas.ops.attention.cuda",
        "bf16",
        accepts=lambda p: not is_quantized(p.get("kv_dtype", "bfloat16")),
        factory="qkv_mapped_bf16",
        name="attention.cuda.bf16_batch",
    ),
    Implementation(
        "attention_qkv",
        "akas.ops.attention.cuda",
        "bf16",
        priority=20,
        accepts=lambda p: is_quantized(p.get("kv_dtype", "bfloat16")),
        factory="qkv_mapped_fp8",
        name="attention.cuda.fp8",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.cuda",
        "bf16",
        factory="mapped_bf16",
        name="attention.cuda.bf16_batch",
    ),
    Implementation(
        "attention_block",
        "akas.ops.attention.cuda",
        "bf16",
        factory="block_bidirectional_bf16",
        space=(
            ("query_tile", (1, 2, 4, 8, 16, 32)),
            ("key_rows", (32, 64, 128)),
            ("threads", (64, 128, 256)),
        ),
        name="attention.cuda.bf16_block_bidirectional",
    ),
    Implementation(
        "attention_qkv",
        "akas.ops.attention.cuda",
        "block-fp8",
        accepts=lambda p: not is_quantized(p.get("kv_dtype", "bfloat16")),
        factory="qkv_mapped_bf16",
        name="attention.cuda.block_fp8_qkv_bf16",
    ),
    Implementation(
        "attention_block",
        "akas.ops.attention.cuda",
        "block-fp8",
        factory="block_bidirectional_bf16",
        space=(
            ("query_tile", (16, 8, 4, 32, 2, 1)),
            ("key_rows", (32, 64, 128)),
            ("threads", (128, 256, 64)),
        ),
        name="attention.cuda.block_fp8_block_bidirectional",
    ),
    Implementation(
        "attention_block",
        "akas.ops.attention.cuda",
        "block-fp8",
        priority=0,
        accepts=lambda p: (
            p.get("uniform_limit", False)
            and p["capacity"] % 64 == 0
            and p["d"] == 256
            and p["heads"] == 4 * p["kv_heads"]
            and p["chunk"] % 16 == 0
        ),
        factory="uniform_block",
        space=(("tile", ((64, 64, 1), (64, 32, 2), (64, 32, 1), (32, 64, 1))),),
        name="attention.cuda.uniform_block",
    ),
    Implementation(
        "attention_qkv",
        "akas.ops.attention.webgpu",
        "bf16",
        provider="webgpu",
        factory="qkv_mapped_webgpu",
        name="attention.webgpu.bf16_batch",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.webgpu",
        "bf16",
        provider="webgpu",
        factory="mapped_webgpu",
        name="attention.webgpu.bf16_batch",
    ),
    Implementation(
        "attention_kv",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="decode",
        factory="kv",
        name="attention.cuda.decode",
    ),
    Implementation(
        "attention_partial",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="decode",
        factory="partial_bf16",
        name="attention.cuda.decode",
    ),
    Implementation(
        "attention_q",
        "akas.ops.attention.cuda",
        "block-fp8",
        factory="query",
        name="attention.cuda.decode",
    ),
    Implementation(
        "attention_merge",
        "akas.ops.attention.cuda",
        "block-fp8",
        factory="merge_native",
        name="attention.cuda.decode",
    ),
    Implementation(
        "attention_kv",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="prefill",
        required=("slots", "chunk"),
        factory="kv_chunk",
        name="attention.cuda.prefill",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.cuda",
        "block-fp8",
        phase="prefill",
        required=("slots", "chunk"),
        factory="native",
        name="attention.cuda.prefill",
    ),
    Implementation(
        "rms_rope",
        "akas.ops.attention.hip",
        "reference",
        provider="hip",
        targets=("gfx1031",),
        required=("r", "h", "d", "theta", "position_limit", "eps", "norm_algorithm"),
        accepts=lambda p: (
            p["d"] == 64
            and p.get("provider") == "webgpu"
            and p["norm_algorithm"] in ("serial-tree", "parallel-tree", "subgroup")
        ),
        factory="rms_rope",
        name="attention.hip.rms_rope",
        space=(
            ("placement", ("ordered", "prefix", "sink", "early")),
            ("permute", (False, True)),
            ("table", (False, True)),
        ),
    ),
    Implementation(
        "rope",
        "akas.ops.attention.kernel",
        "reference",
        factory="rope",
        name="attention.reference",
        semantic_keys=("r", "h", "d", "theta", "position_limit"),
        space=(("rope_heads_per_block", (False, True)),),
    ),
    Implementation(
        "cache_write",
        "akas.ops.attention.kernel",
        "reference",
        factory="cache_write",
        name="attention.reference",
    ),
    Implementation(
        "cache_write_single",
        "akas.ops.attention.kernel",
        "reference",
        factory="cache_write_single",
        name="attention.reference",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.kernel",
        "reference",
        accepts=_cache_abi,
        factory="attention",
        name="attention.reference",
    ),
    Implementation(
        "rope",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        factory="rope",
        name="attention.reference",
    ),
    Implementation(
        "cache_write",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        factory="cache_write",
        name="attention.reference",
    ),
    Implementation(
        "cache_write_pair",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        factory="cache_write_pair",
        name="attention.reference",
    ),
    Implementation(
        "cache_write_single",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        factory="cache_write_single",
        name="attention.reference",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        factory="attention",
        name="attention.reference",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.cuda",
        "reference",
        priority=30,
        defaults=(("prefill_precision", "float16"),),
        accepts=lambda p: _cache_abi(p) and p.get("optimized", False) and p["d"] == 64,
        factory="floating",
        name="attention.cuda.floating",
    ),
    Implementation(
        "attention_partial",
        "akas.ops.attention.kernel",
        "reference",
        priority=30,
        defaults=(("prefill_precision", "float16"),),
        accepts=lambda p: p.get("optimized", False),
        factory="partial_floating",
        name="attention.cuda.floating",
    ),
    Implementation(
        "attention_merge",
        "akas.ops.attention.kernel",
        "reference",
        priority=30,
        defaults=(("prefill_precision", "float16"),),
        accepts=lambda p: p.get("optimized", False),
        factory="merge_floating",
        name="attention.cuda.floating",
    ),
    Implementation(
        "attention_partial",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        priority=30,
        accepts=lambda p: p.get("optimized", False),
        factory="partial_floating",
        name="attention.floating",
    ),
    Implementation(
        "attention_merge",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        priority=30,
        accepts=lambda p: p.get("optimized", False),
        factory="merge_floating",
        name="attention.floating",
    ),
    Implementation(
        "attention_decode_workspace",
        "akas.ops.attention.cuda",
        "block-fp8",
        factory="decode",
        name="attention.cuda.workspace",
    ),
    Implementation(
        "attention_chunk_active",
        "akas.ops.attention.kernel",
        "block-fp8",
        factory="chunk_active",
        name="attention.pipeline",
    ),
    Implementation(
        "attention_chunk_partial",
        "akas.ops.attention.cuda",
        "block-fp8",
        space=(("key_rows", (64, 32, 128)), ("packed_loads", (False, True))),
        semantic_keys=("slots", "chunk", "capacity", "splits"),
        accepts=lambda p: not p.get("hopper"),
        factory="partial",
        name="attention.cuda.split",
    ),
    Implementation(
        "attention_chunk_partial",
        "akas.ops.attention.cuda",
        "block-fp8",
        targets=("sm_90a",),
        space=(("query_tokens", (8, 4, 16)), ("key_rows", (64, 32, 128))),
        semantic_keys=("slots", "chunk", "capacity", "splits"),
        accepts=lambda p: p.get("hopper", False),
        factory="hopper_prefill_split_partial",
        name="attention.hardware.hopper.attention",
    ),
    Implementation(
        "attention_chunk_merge",
        "akas.ops.attention.cuda",
        "block-fp8",
        factory="chunk",
        name="attention.cuda.split",
    ),
    Implementation(
        "attention_chunk_hopper",
        "akas.ops.attention.cuda",
        "block-fp8",
        targets=("sm_90a",),
        space=(("query_rows", (128, 64, 256)), ("threads", (256, 128, 512))),
        semantic_keys=("slots", "chunk", "capacity"),
        factory="attention",
        name="attention.hardware.hopper.prefill",
    ),
)

IMPLEMENTATIONS += tuple(
    Implementation(
        "attention_cache_pad",
        "akas.ops.attention.kernel",
        "reference",
        provider=provider,
        factory="cache_pad",
        name="attention.cache_pad",
    )
    for provider in ("cuda", "webgpu")
)

IMPLEMENTATIONS += tuple(
    Implementation(
        "attention_cache_extent",
        "akas.ops.attention.kernel",
        "reference",
        provider=provider,
        factory="cache_extent",
        name="attention.cache_extent",
    )
    for provider in ("cuda", "webgpu")
)

IMPLEMENTATIONS += (
    Implementation(
        "window_merge",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=-1,
        factory="window_merge_subgroup",
        name="attention.webgpu.window_merge_subgroup",
    ),
    Implementation(
        "attention",
        "akas.ops.attention.cuda",
        "reference",
        priority=35,
        defaults=(
            ("prefill_precision", "float16"),
            ("async_loads", True),
            ("query_rows", 32),
            ("key_rows", 64),
            ("stages", 2),
            ("threads", 128),
        ),
        space=(
            ("async_loads", (True, False)),
            ("query_rows", (32, 64, 16)),
            ("key_rows", (64, 128, 32)),
            ("stages", (2, 1, 3)),
            ("threads", (128, 256)),
            ("min_blocks", (1, 2, 3, 4)),
        ),
        accepts=lambda p: (
            p.get("optimized", False)
            and p.get("chunk", 1) > 1
            and p.get("unit_scales", False)
            and p["kv_dtype"] == "float16"
            and p["d"] == 64
        ),
        factory="floating",
        name="attention.cuda.pipelined",
        reference_keys=("key_rows",),
    ),
)

IMPLEMENTATIONS += (
    Implementation(
        "attention",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=40,
        factory="tiled_prefill",
        name="attention.webgpu.tiled_prefill",
        accepts=lambda p: (
            p.get("optimized", False)
            and p.get("chunk", 1) >= 4
            and p["chunk"] % 4 == 0
            and p["d"] == 64
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
        ),
        space=(
            ("block_q", (4, 8, 16)),
            ("block_k", (16, 32)),
            ("key_pad", (0, 1)),
            ("shared_dtype", ("float16", "float32")),
            ("dot_width", (4, 1)),
            ("packed_shared", (False, True)),
        ),
    ),
)

IMPLEMENTATIONS += tuple(
    Implementation(
        "attention_partial",
        "akas.ops.attention.kernel",
        "reference",
        provider=provider,
        priority=35 if provider == "webgpu" else 25,
        accepts=lambda p: (
            p.get("optimized", False)
            and p["d"] == 64
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
        ),
        factory="tiled_partial_floating",
        name="attention.grouped_decode",
        space=(("shared_dtype", ("float32", "float16")), ("dot_width", (1, 4)))
        if provider == "webgpu"
        else (),
    )
    for provider in ("cuda", "webgpu")
)


def _mma_cache_supported(p):
    if p.get("kv_dtype") == "float16":
        return p.get("unit_scales", False)
    from akas.quantization.formats import get

    try:
        return get("kv", p.get("kv_dtype")).supports(
            "read_packed", (p["r"], p["kh"], p["capacity"], p["d"]), provider="cuda"
        )
    except ValueError:
        return False


IMPLEMENTATIONS += (
    Implementation(
        "attention_partial",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=34,
        factory="blocked_partial",
        defaults=(("key_unroll", 4),),
        space=(("key_unroll", (4, 8, 2)),),
        semantic_keys=("r", "h", "kh", "d", "capacity", "splits", "kv_dtype"),
        accepts=lambda p: (
            p.get("optimized", False)
            and p["d"] == 64
            and p["kv_dtype"] in ("float16", "float32")
        ),
        name="attention.webgpu.blocked_decode",
    ),
    Implementation(
        "attention_partial",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=33,
        factory="channel_partial",
        defaults=(("key_rows", 16),),
        space=(("key_rows", (16, 32)),),
        semantic_keys=("r", "h", "kh", "d", "capacity", "splits", "kv_dtype"),
        accepts=lambda p: (
            p.get("optimized", False)
            and p["d"] == 64
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
            and p["kv_dtype"] == "float16"
            and p.get("unit_scales", False)
        ),
        name="attention.webgpu.channel_decode",
    ),
    Implementation(
        "attention_adaptive_partial",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=40,
        factory="channel_partial",
        defaults=(("key_rows", 32), ("granule", 512)),
        space=(("key_rows", (32, 16)), ("granule", (512, 128, 64))),
        reference_keys=("granule",),
        semantic_keys=("r", "h", "kh", "d", "capacity", "splits", "kv_dtype"),
        accepts=lambda p: (
            p.get("optimized", False)
            and p["d"] == 64
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
            and p["kv_dtype"] == "float16"
            and p.get("unit_scales", False)
        ),
        name="attention.webgpu.adaptive_decode",
    ),
    Implementation(
        "attention_adaptive_partial",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=39,
        factory="packed_channel_partial",
        defaults=(("key_rows", 32), ("granule", 128), ("dot_chains", 1)),
        space=(
            ("key_rows", (32, 64, 128, 16)),
            ("granule", (128, 512, 64)),
            ("dot_chains", (1, 4)),
        ),
        reference_keys=("granule",),
        semantic_keys=("r", "h", "kh", "d", "capacity", "splits", "kv_dtype"),
        accepts=lambda p: (
            p.get("optimized", False)
            and p["d"] == 64
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
            and p["kv_dtype"] == "float16"
            and p.get("unit_scales", False)
        ),
        name="attention.webgpu.packed_decode",
    ),
    Implementation(
        "attention_adaptive_partial",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=39,
        factory="two_pass_partial",
        defaults=(
            ("granule", 128),
            ("key_lanes", 8),
            ("value_unroll", 8),
            ("value_chains", 4),
        ),
        space=(
            ("key_lanes", (8, 16, 4)),
            ("value_unroll", (8, 16, 4)),
            ("value_chains", (4, 1)),
        ),
        reference_keys=("granule",),
        semantic_keys=("r", "h", "kh", "d", "capacity", "splits", "kv_dtype"),
        accepts=lambda p: (
            p.get("optimized", False)
            and p["d"] == 64
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
            and p["kv_dtype"] == "float16"
            and p.get("unit_scales", False)
            and (p["capacity"] <= 16384 or p["capacity"] % 128 == 0)
            and (
                (p["capacity"] + p.get("splits", 16) * 128 - 1)
                // (p.get("splits", 16) * 128)
                * 128
                * (p["h"] // p["kh"])
                + (p["h"] // p["kh"])
                + 2 * (p["h"] // p["kh"])
            )
            * 4
            <= 32768
        ),
        name="attention.webgpu.two_pass_decode",
    ),
    Implementation(
        "attention_adaptive_partial",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=38,
        factory="buffered_partial",
        defaults=(
            ("granule", 128),
            ("key_lanes", 8),
            ("value_unroll", 8),
            ("value_chains", 4),
            ("cache_rows", 64),
            ("cache_dtype", "float16"),
        ),
        space=(
            ("key_lanes", (8, 16, 4)),
            ("cache_dtype", ("float16", "float32")),
            ("cache_rows", (64, 32)),
            ("value_unroll", (8, 16)),
        ),
        reference_keys=("granule",),
        semantic_keys=("r", "h", "kh", "d", "capacity", "splits", "kv_dtype"),
        accepts=lambda p: (
            p.get("optimized", False)
            and p["d"] == 64
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4)
            and p.get("splits", 16) >= 256
            and p["kv_dtype"] == "float16"
            and p.get("unit_scales", False)
            and (p["capacity"] <= 16384 or p["capacity"] % 128 == 0)
        ),
        name="attention.webgpu.buffered_decode",
    ),
    Implementation(
        "attention_merge",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=31,
        factory="stream_merge",
        accepts=lambda p: (
            p.get("optimized", False) and p["d"] == 64 and p["splits"] <= 512
        ),
        name="attention.webgpu.stream_merge",
    ),
)


IMPLEMENTATIONS += (
    Implementation(
        "attention_partial",
        "akas.ops.attention.cuda",
        "reference",
        factory="mma_partial",
        name="attention.cuda.mma_decode",
        reference_keys=("key_rows",),
        priority=40,
        defaults=(("key_rows", 64), ("stages", 2), ("decode_precision", "float16")),
        space=(
            ("key_rows", (64, 128)),
            ("stages", (2, 1, 3)),
            ("copy_complete_tiles", (False, True)),
            ("min_blocks", (1, 2, 3, 4)),
        ),
        accepts=lambda p: (
            p.get("optimized", False)
            and p.get("d") == 64
            and p.get("decode_precision", "float16") == "float16"
            and _mma_cache_supported(p)
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (2, 4, 8, 16)
            and (p["capacity"] >= 4096 or p.get("decode_precision") == "float16")
        ),
    ),
)


IMPLEMENTATIONS += (
    Implementation(
        "attention",
        "akas.ops.attention.cuda",
        "reference",
        factory="packed_prefill",
        name="attention.cuda.packed_prefill",
        priority=40,
        defaults=(
            ("prefill_precision", "float16"),
            ("query_rows", 64),
            ("key_rows", 64),
            ("stages", 1),
            ("threads", 128),
            ("pipeline_group", 8),
            ("group_queries", True),
        ),
        space=(("query_rows", (64, 128)), ("stages", (1, 2)), ("threads", (128, 256))),
        reference_keys=("key_rows",),
        accepts=lambda p: (
            p.get("optimized", False)
            and p.get("chunk", 1) > 1
            and p.get("d") == 64
            and p.get("kv_dtype") not in ("float16", "float32")
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
            and p["capacity"] >= 4096
            and _mma_cache_supported(p)
        ),
    ),
)


# Row-local MMA removes cross-warp barriers while retaining the established
# two-half, per-lane F32 reduction order. Staging owns finite zero padding.
IMPLEMENTATIONS += (
    Implementation(
        "attention",
        "akas.ops.attention.cuda",
        "reference",
        factory="floating_ordered",
        name="attention.cuda.ordered",
        priority=40,
        targets=("sm_89",),
        defaults=(
            ("prefill_precision", "float16"),
            ("async_loads", True),
            ("query_rows", 64),
            ("key_rows", 64),
            ("stages", 1),
            ("threads", 128),
        ),
        space=(
            ("query_rows", (64,)),
            ("key_rows", (64,)),
            ("stages", (1,)),
            ("threads", (128,)),
        ),
        reference_keys=("key_rows",),
        accepts=lambda p: (
            p.get("optimized", False)
            and p.get("chunk", 1) >= 256
            and p.get("d") == 64
            and p.get("unit_scales", False)
            and p.get("staged_kv", False)
            and p["kv_dtype"] == "float16"
            and p["capacity"] % 256 == 0
        ),
    ),
)


for _kind, _positions, _names, _module in (
    ("rotary_partial", (1,), ("out",), "kernel"),
    ("qkv_split", (-3, -2, -1), ("q", "k", "v"), "kernel"),
    ("window_cache", (2, 3), ("kc", "vc"), "kernel"),
    ("window_attention", (-1,), ("out",), "cuda"),
    ("window_merge", (1,), ("out",), "kernel"),
):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI(_positions, _names)
    IMPLEMENTATIONS += (
        Implementation(
            _kind,
            "akas.ops.attention." + _module,
            "reference",
            factory=_kind,
            name="attention." + _kind,
        ),
    )


OUTPUT_ARGUMENTS["reference"]["rotary_table"] = OutputABI((1,), ("out",))
OUTPUT_ARGUMENTS["reference"]["window_grouped"] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS += (
    Implementation(
        "rotary_table",
        "akas.ops.attention.kernel",
        "reference",
        factory="rotary_table",
        name="attention.cuda.rotary_table",
    ),
    Implementation(
        "window_grouped",
        "akas.ops.attention.cuda",
        "reference",
        factory="window_grouped",
        name="attention.cuda.window_grouped",
        space=(("key_rows", (64, 32, 128)),),
    ),
)


OUTPUT_ARGUMENTS["reference"]["cooperative_merge"] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS += (
    Implementation(
        "cooperative_merge",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="cooperative_merge",
        name="attention.webgpu.cooperative_merge",
    ),
)


for _kind in ("cooperative_scores", "cooperative_values"):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI((-1,), ("out",))
    IMPLEMENTATIONS += (
        Implementation(
            _kind,
            "akas.ops.attention.webgpu",
            "reference",
            provider="webgpu",
            factory=_kind,
            name="attention.webgpu." + _kind,
            space=(
                ("score_tile", (64, 32, 128, 256)),
                ("score_float_shared", (False, True)),
                ("score_unroll", (False, True)),
            )
            if _kind == "cooperative_scores"
            else (("value_tile", (64, 32, 16)), ("value_float_shared", (False, True))),
        ),
    )

OUTPUT_ARGUMENTS["reference"]["projected_gate_merge"] = OutputABI((3,), ("out",))
IMPLEMENTATIONS += (
    Implementation(
        "projected_gate_merge",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="projected_gate_merge",
        name="attention.webgpu.projected_gate_merge",
    ),
)

OUTPUT_ARGUMENTS["reference"]["qk_norm_rotary_cache"] = OutputABI(
    (5, 6, 7), ("out", "kc", "vc")
)
IMPLEMENTATIONS += (
    Implementation(
        "qk_norm_rotary_cache",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="qk_norm_rotary_cache",
        name="attention.webgpu.qk_norm_rotary_cache",
    ),
)

OUTPUT_ARGUMENTS["reference"]["rotary_compact"] = OutputABI((1,), ("out",))

OUTPUT_ARGUMENTS["reference"]["head_rms_rotary"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["reference"]["causal_grouped"] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS += tuple(
    Implementation(
        "head_rms_rotary",
        "akas.ops.attention.kernel",
        "reference",
        provider=provider,
        factory="head_rms_rotary",
    )
    for provider in ("cuda", "webgpu")
)
IMPLEMENTATIONS += tuple(
    Implementation(
        "causal_grouped",
        "akas.ops.attention.kernel",
        "reference",
        provider=provider,
        factory="causal_grouped",
    )
    for provider in ("cuda", "webgpu")
)
IMPLEMENTATIONS += (
    Implementation(
        "rotary_compact",
        "akas.ops.attention.kernel",
        "reference",
        factory="rotary_compact",
        name="attention.cuda.rotary_compact",
    ),
    Implementation(
        "rotary_pair",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        factory="rotary_pair",
        name="attention.webgpu.rotary_pair",
    ),
    Implementation(
        "rotary_cache_q8",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        factory="rotary_cache_q8",
        name="attention.webgpu.rotary_cache_q8",
    ),
)


IMPLEMENTATIONS += (
    Implementation(
        "window_grouped",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=-1,
        factory="window_decode",
        name="attention.webgpu.window_blocked",
        defaults=(("key_unroll", 4),),
        space=(("key_unroll", (4, 2, 8)),),
    ),
)

# Circular cache addressing and compact RoPE share the request ABI on both GPUs.
IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.attention." + module,
        "reference",
        provider="webgpu",
        factory=factory,
        name="attention.webgpu." + kind,
        defaults=(("provider", "webgpu"),),
    )
    for kind, module, factory in (
        ("window_cache", "kernel", "window_cache"),
        ("qkv_split", "kernel", "qkv_split"),
        ("window_merge", "webgpu", "window_merge"),
        ("rotary_compact", "kernel", "rotary_compact"),
        ("window_attention", "webgpu", "window_prefill"),
        ("window_grouped", "webgpu", "window_decode"),
    )
)
IMPLEMENTATIONS += (
    Implementation(
        "window_attention",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=20,
        factory="window_prefill_g6",
        name="attention.webgpu.window_prefill_g6",
        accepts=lambda p: p["h"] % p["kh"] == 0 and p["h"] // p["kh"] == 6,
    ),
    Implementation(
        "attention_fp8",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=45,
        factory="tiled_prefill_fp8",
        name="attention.webgpu.nanbeige_fp8",
    ),
    Implementation(
        "attention_partial_fp8",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        priority=45,
        factory="partial_floating_wide_fp8",
        name="attention.webgpu.nanbeige_fp8_partial",
    ),
    Implementation(
        "attention_merge_fp8",
        "akas.ops.attention.kernel",
        "reference",
        provider="webgpu",
        priority=45,
        factory="merge_floating_tiled_fp8",
        name="attention.webgpu.nanbeige_fp8_merge",
    ),
)

OUTPUT_ARGUMENTS["reference"]["full_attention"] = OutputABI((-1,), ("out",))
for _kind in ("full_attention_matrix", "full_attention_softmax"):
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["reference"]["full_attention_flash_partial"] = OutputABI(
    (-2, -1), ("partial", "stats")
)
OUTPUT_ARGUMENTS["reference"]["full_attention_flash_merge"] = OutputABI((-1,), ("out",))
IMPLEMENTATIONS += (
    Implementation(
        "full_attention_flash_partial",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="full_attention_flash_partial",
        space=(("query_rows", (32, 16)),),
    ),
    Implementation(
        "full_attention_flash_merge",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="full_attention_flash_merge",
    ),
    Implementation(
        "full_attention_matrix",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="full_attention_matrix",
        space=(
            (
                "tile_geometry",
                ((32, 64, 4, 4), (64, 64, 4, 4), (64, 64, 8, 8), (32, 64, 4, 8)),
            ),
            ("tile_k", (16, 32)),
        ),
    ),
    Implementation(
        "full_attention_softmax",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="full_attention_softmax",
        space=(("threads", (128, 256, 64)),),
    ),
)
IMPLEMENTATIONS += (
    Implementation(
        "full_attention",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="full_attention",
        name="attention.webgpu.full_attention",
        accepts=lambda p: p["d"] in (32, 64, 128) and 0 < p["chunk"] <= 2048,
    ),
    Implementation(
        "full_attention",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="full_attention_small_heads",
        name="attention.webgpu.full_attention_small_heads",
        accepts=lambda p: 0 < p["d"] < 32 and 0 < p["chunk"] <= 2048,
        space=(("threads", (32, 64)),),
    ),
    Implementation(
        "full_attention",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        priority=-1,
        factory="full_attention_tiled",
        name="attention.webgpu.full_attention_tiled",
        accepts=lambda p: p["d"] == 64,
        space=(("query_rows", (8, 16, 4)),),
    ),
)

OUTPUT_ARGUMENTS["reference"]["qkv_rotary_cache"] = OutputABI(
    (1, 2, 3), ("q", "kc", "vc")
)
IMPLEMENTATIONS += (
    Implementation(
        "qkv_rotary_cache",
        "akas.ops.attention.kernel",
        "reference",
        factory="qkv_rotary_cache",
        name="attention.cuda.qkv_rotary_cache",
    ),
)


OUTPUT_ARGUMENTS["reference"]["window_attention_current"] = OutputABI((-1,), ("out",))
OUTPUT_ARGUMENTS["reference"]["window_cache_tail"] = OutputABI((2, 3), ("kc", "vc"))
IMPLEMENTATIONS += (
    Implementation(
        "window_attention_current",
        "akas.ops.attention.cuda",
        "reference",
        factory="window_attention",
        defaults=(("current_chunk", True),),
        name="attention.cuda.window_current",
    ),
    Implementation(
        "window_cache_tail",
        "akas.ops.attention.kernel",
        "reference",
        factory="window_cache_tail",
        name="attention.cuda.window_tail",
    ),
)


from dataclasses import replace as _with_tma

IMPLEMENTATIONS = tuple(
    _with_tma(item, space=(*item.space, ("tma", (False, True))))
    if item.provider == "cuda" and item.name == "attention.cuda.pipelined"
    else item
    for item in IMPLEMENTATIONS
)

for _kind, _abi in (
    ("relative_attention_partials", OutputABI((-1,), ("out",))),
    ("commit_relative_cache", OutputABI((2, 3), ("kc", "vc"))),
):
    OUTPUT_ARGUMENTS["reference"][_kind] = _abi
    VALIDATIONS[_kind] = relative_cache_validation
    IMPLEMENTATIONS += (
        Implementation(_kind, "akas.ops.attention.kernel", "reference", factory=_kind),
        Implementation(
            _kind,
            "akas.ops.attention.webgpu",
            "reference",
            provider="webgpu",
            factory=_kind,
        ),
    )

IMPLEMENTATIONS += (
    Implementation(
        "window_merge",
        "akas.ops.attention.cuda",
        "reference",
        factory="window_merge_streamed",
        targets=("sm_89",),
        priority=9,
        required=("d", "splits"),
        accepts=lambda p: p["d"] == 128 and p["splits"] >= 256,
        defaults=(("columns", 16),),
        space=(("columns", (16, 8, 32)),),
    ),
)

OUTPUT_ARGUMENTS["reference"]["relative_controls"] = OutputABI((-1,), ("out",))
VALIDATIONS["relative_controls"] = relative_controls_validation
OUTPUT_ARGUMENTS["reference"]["relative_attention_webgpu"] = OutputABI((-1,), ("out",))
VALIDATIONS["relative_attention_webgpu"] = relative_webgpu_validation
IMPLEMENTATIONS += (
    Implementation(
        "relative_controls",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="relative_controls",
    ),
    Implementation(
        "relative_attention_webgpu",
        "akas.ops.attention.webgpu",
        "reference",
        provider="webgpu",
        factory="relative_prefill_attention",
    ),
)

OUTPUT_ARGUMENTS["reference"]["relative_prefill_attention"] = OutputABI((-1,), ("out",))
VALIDATIONS["relative_prefill_attention"] = relative_prefill_validation
OUTPUT_ARGUMENTS["reference"]["relative_decode_grouped"] = OutputABI((-1,), ("out",))
VALIDATIONS["relative_decode_grouped"] = relative_cache_validation
IMPLEMENTATIONS += (
    Implementation(
        "relative_prefill_attention",
        "akas.ops.attention.cuda",
        "reference",
        factory="relative_prefill_attention",
        space=(
            ("query_rows", (16, 32, 64, 128)),
            ("key_rows", (64, 32, 128, 16)),
        ),
    ),
    Implementation(
        "relative_prefill_attention",
        "akas.ops.attention.cuda",
        "reference",
        factory="relative_prefill_contiguous",
        targets=("sm_89",),
        priority=9,
        required=("chunk", "h", "kh", "d"),
        accepts=lambda p: (
            p["chunk"] >= 512
            and p["h"] % p["kh"] == 0
            and 1 <= p["h"] // p["kh"] <= 4
            and p["d"] % 32 == 0
        ),
        defaults=(("reuse_kv", False), ("query_rows", 16), ("key_rows", 64)),
        space=(
            ("reuse_kv", (False, True)),
            ("query_rows", (16, 32, 64, 128)),
            ("key_rows", (64, 32, 128, 16)),
        ),
    ),
    Implementation(
        "relative_decode_grouped",
        "akas.ops.attention.cuda",
        "reference",
        factory="relative_decode_grouped",
    ),
    Implementation(
        "relative_decode_grouped",
        "akas.ops.attention.cuda",
        "reference",
        factory="relative_decode_grouped",
        name="attention.cuda.relative_decode_contiguous",
        targets=("sm_89",),
        priority=20,
        required=("r", "capacity", "extent"),
        defaults=(("bulk_cache", True),),
        accepts=lambda p: (
            p["r"] >= 64 or (p["r"] >= 16 and p["capacity"] > p["extent"])
        ),
    ),
    Implementation(
        "relative_decode_grouped",
        "akas.ops.attention.cuda",
        "reference",
        factory="relative_decode_grouped",
        name="attention.cuda.relative_decode_single_contiguous",
        targets=("sm_89",),
        priority=9,
        required=("r",),
        defaults=(("bulk_cache", True),),
        accepts=lambda p: p["r"] == 1,
    ),
    Implementation(
        "relative_decode_grouped",
        "akas.ops.attention.cuda",
        "reference",
        factory="relative_decode_live_splits",
        targets=("sm_89",),
        priority=9,
        required=("r", "capacity", "extent"),
        accepts=lambda p: p["r"] == 1 and p["capacity"] > p["extent"],
    ),
    Implementation(
        "relative_decode_grouped",
        "akas.ops.attention.cuda",
        "reference",
        factory="relative_decode_reuse_cache_tile",
        targets=("sm_89",),
        priority=8,
        required=("r", "h", "kh", "d", "tile"),
        accepts=lambda p: (
            p["r"] == 1
            and p["d"] == 128
            and p["tile"] == 64
            and p["h"] % p["kh"] == 0
            and 1 <= p["h"] // p["kh"] <= 4
        ),
    ),
)


IMPLEMENTATIONS += (
    Implementation(
        "cooperative_scores",
        "akas.ops.attention.hip",
        "reference",
        provider="hip",
        priority=45,
        factory="persistent_scores",
        name="attention.hip.persistent_scores",
        defaults=(("score_tile", 64), ("tiles_per_cta", 4)),
        space=(
            ("score_tile", (16, 32, 64, 128)),
            ("tiles_per_cta", (1, 2, 4, 8, 16)),
        ),
        accepts=lambda p: (
            p.get("r") == 1
            and p["d"] in (64, 128)
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
        ),
    ),
    Implementation(
        "cooperative_values",
        "akas.ops.attention.hip",
        "reference",
        provider="hip",
        priority=45,
        factory="adaptive_values",
        name="attention.hip.adaptive_values",
        defaults=(("value_tile", 64), ("extent_limit", 0)),
        space=(("value_tile", (16, 32, 64)), ("extent_limit", (0,))),
        accepts=lambda p: (
            p.get("r") == 1
            and p["d"] in (64, 128)
            and p["h"] % p["kh"] == 0
            and p["h"] // p["kh"] in (1, 2, 4, 8)
        ),
    ),
)


# HIP registers the portable implementations from kernel.py while retaining
# provider-specific routing and schedule identities.
SHARED_KERNELS = {
    "attention": "simt_attention",
    "commit_relative_cache": "simt_commit_relative_cache",
    "relative_attention_partials": "simt_relative_attention_partials",
    "window_merge": "simt_window_merge",
}
HIP_DIRECT_KERNELS = {"mapped_webgpu": "mapped_webgpu"}


for _original, _loads in (
    ("attention_partial", ("masked", "full", "bounded")),
    ("window_attention", ("masked", "full")),
):
    _kind = "tile_" + _original
    _required = ("r", "h", "kh", "d", "capacity", "splits", "kv_dtype", "unit_scales")
    OUTPUT_ARGUMENTS["reference"][_kind] = OutputABI((5,), ("out",))
    IMPLEMENTATIONS += (
        Implementation(
            _kind,
            "akas.ops.attention.hip",
            "reference",
            provider="hip",
            factory="tile_attention",
            name="attention.hip." + _kind,
            required=_required,
            space=(("tile_loads", _loads),),
        ),
    )
    _grouped = "grouped_" + _original
    _pipelined = "pipelined_" + _original
    OUTPUT_ARGUMENTS["reference"][_pipelined] = OUTPUT_ARGUMENTS["reference"][_kind]
    IMPLEMENTATIONS += (
        Implementation(
            _pipelined,
            "akas.ops.attention.hip",
            "reference",
            provider="hip",
            targets=("gfx1031",),
            factory="pipelined_attention",
            name="attention.hip." + _pipelined,
            required=(*_required, "copy_mode", "copy_elements"),
            accepts=lambda p: (
                p["copy_mode"] in ("full", "bounded")
                and type(p["copy_elements"]) is int
                and p["copy_elements"] in (1, 2, 4, 8)
            ),
            space=(
                ("permute", (False, True)),
                (
                    "tile_pipeline",
                    (
                        "original",
                        "scalar",
                        "unrolled",
                        "double",
                        "triple",
                        "keys-2",
                        "keys-4",
                        "keys-8",
                        "keys-16",
                        "values-2",
                        "values-4",
                        "kv-2",
                        "kv-4",
                        "defer",
                        "stagger",
                        *(
                            ("stagger-raw", "readlane+stagger-raw")
                            if _original == "attention_partial"
                            else ()
                        ),
                        "broadcast",
                        "readlane",
                        "keys-4+readlane",
                        "kv-2+readlane",
                        "kv-4+readlane",
                    ),
                ),
            ),
        ),
    )
    OUTPUT_ARGUMENTS["reference"][_grouped] = OUTPUT_ARGUMENTS["reference"][_kind]
    IMPLEMENTATIONS += (
        Implementation(
            _grouped,
            "akas.ops.attention.hip",
            "reference",
            provider="hip",
            factory="grouped_attention",
            name="attention.hip." + _grouped,
            required=(*_required, "copy_mode"),
            accepts=lambda p: p["copy_mode"] in ("full", "bounded"),
            space=(
                (
                    "copy_elements",
                    (1, 2, 4) if _original == "attention_partial" else (1, 2, 4, 8),
                ),
            ),
        ),
    )


def _hip_implementations():
    from dataclasses import replace

    family = __name__.rsplit(".", 1)[0]
    result = []
    for item in IMPLEMENTATIONS:
        if item.provider != "webgpu":
            continue
        source = item.module_name.rsplit(".", 1)[-1]
        if source not in ("kernel", "webgpu"):
            continue
        shared = (
            SHARED_KERNELS.get(item.factory, item.factory)
            if source == "webgpu"
            else item.factory
        )
        direct = HIP_DIRECT_KERNELS.get(item.factory) if source == "webgpu" else None
        factory = f"_kernel_{shared}" if direct is None else direct
        result.append(
            replace(
                item,
                module=f"{family}.hip",
                factory=factory,
                provider="hip",
                name=item.identifier,
            )
        )
    return tuple(result)


IMPLEMENTATIONS += (
    Implementation(
        "full_attention",
        "akas.ops.attention.hip",
        "reference",
        provider="hip",
        priority=30,
        targets=("gfx1031",),
        factory="full_attention_small_heads_reference",
        name="attention.hip.full_attention_small_heads_reference",
        accepts=lambda p: p["d"] == 24 and p["chunk"] in (300, 400),
    ),
)


IMPLEMENTATIONS += (
    Implementation(
        "full_attention",
        "akas.ops.attention.hip",
        "reference",
        provider="hip",
        priority=30,
        targets=("gfx1031",),
        factory="full_attention_small_heads_reference_32",
        name="attention.hip.full_attention_small_heads_reference_32",
        accepts=lambda p: p["d"] == 32 and p["chunk"] in (300, 400),
    ),
)


OUTPUT_ARGUMENTS["reference"]["full_attention_reference_flash"] = OutputABI(
    (-1,), ("out",)
)
VALIDATIONS["full_attention_reference_flash"] = (
    full_attention_reference_flash_validation
)
IMPLEMENTATIONS += (
    Implementation(
        "full_attention_reference_flash",
        "akas.ops.attention.hip",
        "reference",
        provider="hip",
        targets=("gfx1031",),
        factory="full_attention_reference_flash",
        name="attention.hip.full_attention_reference_flash",
        accepts=lambda p: p["d"] == 64 and 0 < p["chunk"] <= 2048,
    ),
)

IMPLEMENTATIONS += _hip_implementations()
