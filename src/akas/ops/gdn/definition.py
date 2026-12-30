"""Contracts and implementation choices for gdn."""

from akas.kernels.spec import OutputABI
from akas.kernels.spec import Implementation
from akas.ops.gdn.validation import VALIDATIONS as VALIDATIONS


def _native_conv_outputs(call):
    if (
        call.parameters.get("full_checkpoints")
        or "checkpoints" in call.bindings
        or len(call.arguments) == 6
    ):
        indexes = (4, 5) if call.parameters.get("commit") is False else (3, 4, 5)
        names = (
            ("out", "checkpoints")
            if call.parameters.get("commit") is False
            else ("state", "out", "checkpoints")
        )
    else:
        indexes = (4,) if call.parameters.get("commit") is False else (3, 4)
        names = ("out",) if call.parameters.get("commit") is False else ("state", "out")
    return OutputABI(indexes, names)


def _native_scan_outputs(call):
    indexes, names = ((7,), ("out",))
    if call.parameters.get("commit", True):
        indexes, names = ((6, 7), ("state", "out"))
    if (
        call.parameters.get("full_checkpoints")
        or "checkpoints" in call.bindings
        or len(call.arguments) == 9
    ):
        indexes, names = ((*indexes, 8), (*names, "checkpoints"))
    return OutputABI(indexes, names)


def fp8_decode_gdn(ctx, block):
    prefix = block.mixer_prefix
    for name, dest in (("in_proj_qkv", "qkv"), ("in_proj_z", "z")):
        ctx.fp8(prefix + name, ctx.buffers["normal"], ctx.buffers[dest])
    for name in ("a", "b"):
        ctx.bf16(prefix + "in_proj_" + name, ctx.buffers["normal"], ctx.buffers[name])
    state, history = ctx.executor.states[block.index]
    ctx.emit(
        "gdn_conv",
        dict(r=ctx.rows),
        ctx.buffers["qkv"],
        ctx.weights[prefix + "conv1d.weight"],
        ctx.buffers["active"],
        history,
        ctx.buffers["conv"],
    )
    ctx.emit(
        "gdn_prepare",
        dict(r=ctx.rows),
        ctx.buffers["conv"],
        ctx.buffers["a"],
        ctx.buffers["b"],
        ctx.weights[prefix + "dt_bias"],
        ctx.weights[prefix + "A_log"],
        ctx.buffers["gdn_q"],
        ctx.buffers["gdn_k"],
        ctx.buffers["gdn_v"],
        ctx.buffers["gdn_decay"],
        ctx.buffers["gdn_beta"],
    )
    ctx.emit(
        "gdn_recurrent",
        dict(slots=ctx.rows, heads=32, key=128, value=128),
        ctx.buffers["gdn_q"],
        ctx.buffers["gdn_k"],
        ctx.buffers["gdn_v"],
        ctx.buffers["gdn_decay"],
        ctx.buffers["gdn_beta"],
        ctx.buffers["active"],
        state,
        ctx.buffers["gdn_out"],
    )
    ctx.emit(
        "gdn_norm",
        dict(r=ctx.rows, eps=ctx.executor.config.epsilon),
        ctx.buffers["gdn_out"],
        ctx.buffers["z"],
        ctx.weights[prefix + "norm.weight"],
        ctx.buffers["gdn_normal"],
    )
    ctx.fp8(prefix + "out_proj", ctx.buffers["gdn_normal"], ctx.buffers["mixed"])


def fp8_prefill_gdn(ctx, block):
    prefix = block.mixer_prefix
    for name, dest in (("in_proj_qkv", "qkv"), ("in_proj_z", "z")):
        ctx.fp8(prefix + name, "normal", dest)
    for name in ("a", "b"):
        ctx.bf16(prefix + "in_proj_" + name, "normal", name)
    state, history = ctx.model.states[block.index]
    ctx.small(
        "gdn_conv",
        x=ctx.buffers["qkv"],
        w=ctx.weights[prefix + "conv1d.weight"],
        lengths=ctx.buffers["lengths"],
        state=history,
        out=ctx.buffers["conv"],
    )
    ctx.emit(
        "gdn_prepare",
        dict(r=ctx.rows),
        qkv=ctx.buffers["conv"],
        a=ctx.buffers["a"],
        b=ctx.buffers["b"],
        dt=ctx.weights[prefix + "dt_bias"],
        A=ctx.weights[prefix + "A_log"],
        q=ctx.buffers["gdn_q"],
        k=ctx.buffers["gdn_k"],
        v=ctx.buffers["gdn_v"],
        g=ctx.buffers["gdn_decay"],
        beta=ctx.buffers["gdn_beta"],
    )
    ctx.small(
        "gdn_scan",
        q=ctx.buffers["gdn_q"],
        k=ctx.buffers["gdn_k"],
        v=ctx.buffers["gdn_v"],
        g=ctx.buffers["gdn_decay"],
        beta=ctx.buffers["gdn_beta"],
        lengths=ctx.buffers["lengths"],
        state=state,
        out=ctx.buffers["gdn_out"],
    )
    ctx.emit(
        "gdn_norm",
        dict(r=ctx.rows, eps=ctx.model.config.epsilon),
        x=ctx.buffers["gdn_out"],
        z=ctx.buffers["z"],
        w=ctx.weights[prefix + "norm.weight"],
        out=ctx.buffers["gdn_normal"],
    )
    ctx.fp8(prefix + "out_proj", "gdn_normal", "mixed")


def search_policies(graph, commit, *, provider, target):
    if provider == "cuda" and any(
        call.kind in ("qwen4_gdn_scan", "qwen4_gdn_scan_int8") for call in graph.calls
    ):
        return [{"chunk_size": size} for size in (32, 64)]
    if (
        graph.contract == "block-fp8"
        and commit is not None
        and any(
            call.kind == "gdn_scan" and call.parameters.get("full_checkpoints")
            for call in graph.calls
        )
    ):
        return [{"commit": "recompute"}]
    return []


def _chunk_prefill(graph, tile):
    """Replace mapped AR scans with a tile solve and an ordered state carry."""
    calls = []
    factors = {}
    recorder = graph.record_pass()
    for call in graph.calls:
        if call.kind not in ("qwen4_gdn_scan", "qwen4_gdn_scan_int8"):
            calls.append(call)
            continue
        int8 = call.kind == "qwen4_gdn_scan_int8"
        p = {**call.parameters, "tile": tile}
        slots, heads, chunk, key, value = (
            p[name] for name in ("slots", "heads", "chunk", "key", "value")
        )
        blocks = slots, heads, (chunk + tile - 1) // tile
        if not call.bindings:
            names = (
                ("q", "k", "v", "g", "beta", "mapping", "lengths", "state", "out")
                if not int8
                else (
                    "q",
                    "k",
                    "v",
                    "g",
                    "beta",
                    "mapping",
                    "lengths",
                    "state",
                    "state_scales",
                    "out",
                )
            )
            bindings = dict(zip(names, call.arguments, strict=True))
        else:
            bindings = call.bindings
        args = {name: graph.buffer_at(buffer) for name, buffer in bindings.items()}
        # Every layer has the same geometry and consumes its own factors before
        # the next layer writes them.
        if not factors:
            factors = {
                name: graph.buffer(
                    "gdn.factor." + name, (*blocks, tile, width), "float16"
                )
                for name, width in (
                    ("incoming_key", key),
                    ("delta_value", value),
                    ("incoming_query", key),
                    ("outgoing_key", key),
                    ("causal", tile),
                )
            }
            factors["decay"] = graph.buffer("gdn.factor.decay", blocks, "float32")
        recorder(
            "gdn_chunk_factors",
            p,
            **{name: args[name] for name in ("q", "k", "v", "g", "beta", "lengths")},
            **factors,
        )
        recurrent = "gdn_chunk_recurrent_int8" if int8 else "gdn_chunk_recurrent"
        state_args = (
            {
                name: args[name]
                for name in ("mapping", "lengths", "state", "state_scales", "out")
            }
            if int8
            else {name: args[name] for name in ("mapping", "lengths", "state", "out")}
        )
        recorder(
            recurrent,
            p,
            **factors,
            **state_args,
            label=call.label,
        )
        calls.extend(recorder.take_calls())
    graph.calls = calls


def lower(graph, commit, settings, *, provider, target):
    from dataclasses import replace
    from akas.ops.gdn.definition import journal_prefixes

    if set(settings) - {"commit", "chunk_size"}:
        raise ValueError("unknown recurrent policy key")
    if "chunk_size" in settings:
        tile = settings["chunk_size"]
        if (
            provider != "cuda"
            or graph.contract != "block-fp8"
            or tile not in (16, 32, 64)
        ):
            raise ValueError(
                "chunked GDN requires CUDA block-FP8 and 16, 32 or 64 tokens per tile"
            )
        _chunk_prefill(graph, tile)
    mode = settings.get("commit", "snapshots")
    if mode not in ("snapshots", "recompute"):
        raise ValueError("recurrent commit must be snapshots or recompute")
    if mode == "snapshots" or graph.contract != "block-fp8" or commit is None:
        return (graph, commit)
    scans = [call for call in graph.calls if call.kind in ("gdn_conv", "gdn_scan")]
    if not scans:
        return (graph, commit)
    if not all((call.parameters.get("full_checkpoints") for call in scans)):
        raise ValueError("recompute policy requires a non-mutating verification graph")
    journals = {call.bindings["checkpoints"] for call in scans}
    graph.calls = [
        replace(
            call,
            parameters={
                key: value
                for key, value in call.parameters.items()
                if key != "full_checkpoints"
            },
            bindings={
                key: value
                for key, value in call.bindings.items()
                if key != "checkpoints"
            },
        )
        if call in scans
        else call
        for call in graph.calls
    ]
    commit.calls = [call for call in commit.calls if call.kind != "restore"]
    later = commit.calls
    commit.calls = []
    parameters = scans[0].parameters
    lengths = graph.buffers[graph.request["inputs"]["lengths"]]
    journal_prefixes(
        graph,
        commit,
        slots=parameters["slots"],
        chunk=parameters["chunk"],
        lengths=lengths,
        mode="recompute",
    )
    commit.calls = [
        replace(
            call,
            parameters={
                key: value for key, value in call.parameters.items() if key != "commit"
            },
        )
        for call in commit.calls
    ] + later
    graph.buffers = {
        name: spec for name, spec in graph.buffers.items() if name not in journals
    }
    commit.buffers = graph.buffers
    return (graph, commit)


def separate_workspace(graph, rows, config, *, prefix=""):
    """Declare scratch for separately projected recurrent operands."""
    heads, key, value = (config.value_heads, config.key_dim, config.value_dim)
    channels = 2 * config.key_heads * key + heads * value
    specs = {
        "qkv": (rows, channels),
        "z": (rows, heads * value),
        "a": (rows, heads),
        "b": (rows, heads),
        "conv": (rows, channels),
        "gdn_q": (rows, heads, key),
        "gdn_k": (rows, heads, key),
        "gdn_v": (rows, heads, value),
        "gdn_out": (rows, heads, value),
        "gdn_decay": (rows, heads),
        "gdn_beta": (rows, heads),
        "gdn_normal": (rows, heads * value),
    }
    return {
        name: graph.buffer(
            prefix + name, shape, "bfloat16" if name == "gdn_normal" else "float32"
        )
        for name, shape in specs.items()
    }


def gated_delta(
    graph,
    x,
    weights,
    states,
    controls,
    *,
    config,
    prefix,
    verify=False,
    commit=None,
    dtype="bfloat16",
    conv_kind="gdn_conv",
    chunked=False,
):
    """Compose mapped recurrent mixing and its accepted-prefix replay journal."""
    from akas.ops.linear.definition import project

    rows, width = x.shape
    common = controls["parameters"]
    channels = config.qkv_width
    projection = channels + config.value_width + 2 * config.value_heads
    projected = project(
        graph,
        x,
        weights[prefix + "input.weight"],
        width=width,
        name=prefix + "projection",
        role="journal" if verify else "scratch",
    )
    conv = graph.buffer(prefix + "convolved", (rows, channels), "float32")
    saved = {}
    for name in ("q", "k", "v", "g", "beta"):
        shape = (
            (rows, config.value_heads, config.key_dim)
            if name in ("q", "k", "v")
            else (rows, config.value_heads)
        )
        saved[name] = graph.buffer(
            prefix + name, shape, "float32", role="journal" if verify else "scratch"
        )
    recurrent = graph.buffer(
        prefix + "recurrent", (rows, config.value_heads, config.key_dim), "float32"
    )
    normalized = graph.buffer(prefix + "normalized", (rows, config.value_width), dtype)
    matrix, history = states
    conv_args = (
        projected,
        weights[prefix + "conv1d.weight"],
        controls["mapping"],
        controls["lengths"],
        history,
        conv,
    )
    scan_args = (
        *(saved[name] for name in ("q", "k", "v", "g", "beta")),
        controls["mapping"],
        controls["lengths"],
        matrix,
        recurrent,
    )
    graph(
        conv_kind,
        dict(
            common,
            channels=channels,
            projection=projection,
            **{"commit": False} if verify else {},
        ),
        *conv_args,
    )
    graph(
        "gdn_prepare",
        dict(
            common,
            heads=config.value_heads,
            key_heads=config.key_heads,
            d=config.key_dim,
            channels=channels,
            projection=projection,
        ),
        conv,
        projected,
        weights[prefix + "dt_bias"],
        weights[prefix + "A_log"],
        *(saved[name] for name in ("q", "k", "v", "g", "beta")),
    )
    if chunked:
        tile = 32
        slots, chunk = common["slots"], common["chunk"]
        tiles = (chunk + tile - 1) // tile
        blocks = (slots, config.value_heads, tiles)
        factors = {}
        for name, shape, dtype_name in (
            ("incoming_key", (*blocks, tile, config.key_dim), "float16"),
            ("delta_value", (*blocks, tile, config.value_dim), "float16"),
            ("incoming_query", (*blocks, tile, config.key_dim), "float16"),
            ("outgoing_key", (*blocks, tile, config.key_dim), "float16"),
            ("causal", (*blocks, tile, tile), "float16"),
            ("decay", blocks, "float32"),
        ):
            factors[name] = graph.buffer(f"{prefix}{name}", shape, dtype_name)
        graph(
            "gdn_chunk_factors",
            dict(
                common,
                heads=config.value_heads,
                key=config.key_dim,
                value=config.value_dim,
                tile=tile,
            ),
            *(saved[name] for name in ("q", "k", "v", "g", "beta")),
            controls["lengths"],
            *factors.values(),
        )
        graph(
            "gdn_chunk_recurrent",
            dict(
                common,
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
    else:
        graph(
            "gdn_scan",
            dict(
                common,
                heads=config.value_heads,
                d=config.key_dim,
                tile=32,
                **{"commit": False} if verify else {},
            ),
            *scan_args,
        )
    if verify:
        if commit is None:
            raise ValueError("verification needs a commit graph")
        commit.buffers = graph.buffers
        commit(
            "gdn_conv",
            dict(common, channels=channels, projection=projection),
            *conv_args,
        )
        commit(
            "gdn_scan",
            dict(common, heads=config.value_heads, d=config.key_dim, tile=32),
            *scan_args,
        )
    graph(
        "gdn_norm",
        dict(
            common,
            heads=config.value_heads,
            d=config.value_dim,
            channels=channels,
            projection=projection,
            eps=config.epsilon,
        ),
        recurrent,
        projected,
        weights[prefix + "norm.weight"],
        normalized,
    )
    return project(
        graph,
        normalized,
        weights[prefix + "out_proj.weight"],
        width=width,
        name=prefix + "output",
    )


def journal_prefixes(graph, commit, *, slots, chunk, lengths, mode="snapshots"):
    """Keep native scan snapshots without mutating persistent state until accept.

    Every live prefix has a checkpoint, including the complete window. Zero
    accepted tokens and discarded verification leave recurrent state unchanged.
    """
    from dataclasses import replace

    if mode not in ("snapshots", "recompute"):
        raise ValueError("unknown recurrent commit policy")
    commit.buffers = graph.buffers
    calls = []
    for call in graph.calls:
        if call.kind not in ("gdn_conv", "gdn_scan"):
            calls.append(call)
            continue
        if mode == "recompute":
            from math import prod

            copies = graph.record_pass()
            bindings = dict(call.bindings)
            for name in ("x", "q", "k", "v", "g", "beta"):
                if name not in bindings:
                    continue
                source = graph.buffer_at(bindings[name])
                saved = graph.buffer(
                    "verify.operands." + bindings["state"] + "." + name,
                    source.shape,
                    source.dtype,
                    role="journal",
                )
                shape = (prod(source.shape),)
                source_view = graph.view(saved.name + ".source", source, shape)
                saved_view = graph.view(saved.name + ".flat", saved, shape)
                copies(
                    "copy_buffer",
                    dict(n=shape[0], dtype=source.dtype),
                    x=source_view,
                    out=saved_view,
                )
                bindings[name] = saved.name
            calls.extend(copies.calls)
            calls.append(
                replace(
                    call,
                    parameters={**call.parameters, "commit": False},
                    bindings=bindings,
                )
            )
            commit(
                call.kind,
                call.parameters,
                **{name: graph.buffers[value] for name, value in bindings.items()},
            )
            continue
        state = graph.buffers[call.bindings["state"]]
        saved = graph.buffer(
            "verify.saved." + state.name,
            (slots, chunk, *state.shape[1:]),
            state.dtype,
            role="journal",
        )
        parameters = {**call.parameters, "full_checkpoints": True, "commit": False}
        calls.append(
            replace(
                call,
                parameters=parameters,
                bindings={**call.bindings, "checkpoints": saved.name},
            )
        )
        commit(
            "restore",
            dict(
                slots=slots,
                chunk=chunk,
                shape=list(state.shape[1:]),
                full_checkpoints=True,
            ),
            checkpoints=saved,
            state=state,
            accepted=lengths,
            lengths=lengths,
        )
    graph.calls = calls


OUTPUT_ARGUMENTS = {
    "bf16": {
        "gdn_conv": lambda call: OutputABI(
            (5,) if call.parameters.get("commit") is False else (4, 5),
            ("out",) if call.parameters.get("commit") is False else ("state", "out"),
        ),
        "gdn_conv_tiled": lambda call: OutputABI(
            (5,) if call.parameters.get("commit") is False else (4, 5),
            ("out",) if call.parameters.get("commit") is False else ("state", "out"),
        ),
        "gdn_chunk_factors": OutputABI(
            (5, 6, 7, 8, 9, 10),
            (
                "incoming_key",
                "delta_value",
                "incoming_query",
                "outgoing_key",
                "causal",
                "decay",
            ),
        ),
        "gdn_chunk_recurrent": OutputABI((-2, -1), ("state", "out")),
        "gdn_prepare": OutputABI((4, 5, 6, 7, 8), ("q", "k", "v", "g", "beta")),
        "gdn_scan": lambda call: OutputABI(
            (8,) if call.parameters.get("commit") is False else (7, 8),
            ("out",) if call.parameters.get("commit") is False else ("state", "out"),
        ),
        "gdn_norm": OutputABI((-1,), ("out",)),
    },
    "block-fp8": {
        "gdn_conv": _native_conv_outputs,
        "gdn_conv_prepare": OutputABI(
            (7, 8, 9, 10, 11, 12), ("state", "q", "k", "v", "g", "beta")
        ),
        "gdn_prepare": OutputABI((5, 6, 7, 8, 9), ("q", "k", "v", "g", "beta")),
        "gdn_scan": _native_scan_outputs,
        "gdn_recurrent": OutputABI((6, 7), ("state", "out")),
        "gdn_mapped_recurrent": OutputABI((6, 8), ("state", "out")),
        "gdn_mapped_recurrent_int8": OutputABI(
            (6, 7, 9), ("state", "state_scales", "out")
        ),
        "gdn_chunk_factors": OutputABI(
            (6, 7, 8, 9, 10, 11),
            (
                "incoming_key",
                "delta_value",
                "incoming_query",
                "outgoing_key",
                "causal",
                "decay",
            ),
        ),
        "gdn_chunk_recurrent": OutputABI((-2, -1), ("state", "out")),
        "gdn_chunk_recurrent_int8": OutputABI(
            (-3, -2, -1), ("state", "state_scales", "out")
        ),
        "gdn_norm": OutputABI((-1,), ("out",)),
        "restore": OutputABI((1,), ("state",)),
    },
}
OUTPUT_ARGUMENTS["reference"] = OUTPUT_ARGUMENTS["bf16"]
IMPLEMENTATIONS = (
    Implementation(
        "conv_commit",
        "akas.ops.gdn.kernel",
        "bf16",
        factory="conv_commit",
        name="gdn.verification",
    ),
    Implementation(
        "defer_accept",
        "akas.ops.gdn.kernel",
        "bf16",
        factory="defer_accept",
        name="gdn.verification",
    ),
    Implementation(
        "defer_clear",
        "akas.ops.gdn.kernel",
        "bf16",
        factory="defer_clear",
        name="gdn.verification",
    ),
    Implementation(
        "gdn_deferred",
        "akas.ops.gdn.kernel",
        "bf16",
        factory="gdn_deferred",
        name="gdn.verification",
    ),
    Implementation(
        "gdn_materialize",
        "akas.ops.gdn.kernel",
        "bf16",
        factory="gdn_materialize",
        name="gdn.verification",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.kernel",
        "bf16",
        factory="mapped_conv",
        name="gdn.cuda.bf16_batch",
    ),
    Implementation(
        "gdn_conv_tiled",
        "akas.ops.gdn.kernel",
        "bf16",
        phase="prefill",
        factory="prefill_conv_tiled",
        space=(("tokens", (16, 8, 32)),),
        name="gdn.cuda.bf16_tiled_conv",
    ),
    Implementation(
        "gdn_chunk_factors",
        "akas.ops.gdn.cuda",
        "bf16",
        phase="prefill",
        factory="chunk_factors",
        space=(("threads", (128, 64, 256)), ("blocked_inverse", (True, False))),
        name="gdn.cuda.bf16_chunk_factors",
    ),
    Implementation(
        "gdn_chunk_recurrent",
        "akas.ops.gdn.cuda",
        "bf16",
        phase="prefill",
        factory="chunk_recurrent",
        space=(
            ("value_tile", (32, 16, 64)),
            ("threads", (128, 64, 256)),
            ("stages", (1, 2)),
        ),
        name="gdn.cuda.bf16_chunk_recurrent",
    ),
    Implementation(
        "gdn_prepare",
        "akas.ops.gdn.kernel",
        "bf16",
        factory="mapped_prepare",
        name="gdn.cuda.bf16_batch",
    ),
    Implementation(
        "gdn_norm",
        "akas.ops.gdn.kernel",
        "bf16",
        factory="mapped_norm",
        name="gdn.cuda.bf16_batch",
    ),
    Implementation(
        "gdn_scan",
        "akas.ops.gdn.kernel",
        "bf16",
        space=(("tile", (32, 16, 64, 8)),),
        semantic_keys=("slots", "chunk", "pool", "heads", "d", "commit"),
        factory="mapped_scan",
        name="gdn.cuda.bf16_batch",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="decode",
        factory="decode_conv",
        name="gdn.cuda.decode",
    ),
    Implementation(
        "gdn_recurrent",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="decode",
        factory="decode_recurrent",
        name="gdn.cuda.decode",
    ),
    Implementation(
        "gdn_mapped_recurrent",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="decode",
        factory="vector_recurrent",
        space=(("rows_per_warp", (4, 2, 8)), ("warps", (4, 8, 2))),
        name="gdn.cuda.decode:vector-recurrent",
    ),
    Implementation(
        "gdn_mapped_recurrent_int8",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="decode",
        factory="vector_recurrent_int8",
        space=(("rows_per_warp", (4, 2, 8)), ("warps", (4, 8, 2))),
        name="gdn.cuda.decode:vector-recurrent-int8",
    ),
    Implementation(
        "gdn_prepare",
        "akas.ops.gdn.cuda",
        "block-fp8",
        factory="decode_prepare_bf16",
        name="gdn.cuda.decode",
    ),
    Implementation(
        "gdn_norm",
        "akas.ops.gdn.kernel",
        "block-fp8",
        factory="decode_norm",
        name="gdn.cuda.decode",
    ),
    Implementation(
        "gdn_norm",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="prefill",
        accepts=lambda p: p.get("compact", False),
        priority=0,
        factory="warp_norm",
        space=(("warps", (4, 8, 2)),),
        name="gdn.cuda.prefill:warp-norm",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="prefill",
        required=("slots", "chunk"),
        factory="prefill_conv",
        name="gdn.cuda.prefill",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="prefill",
        priority=5,
        required=("slots", "chunk"),
        accepts=lambda p: p["chunk"] >= 32 and not p.get("full_checkpoints"),
        space=(("tokens", (16, 8, 32)),),
        factory="tiled_prefill_conv",
        name="gdn.cuda.prefill:tiled-conv",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="prefill",
        priority=20,
        required=("slots", "chunk"),
        accepts=lambda p: p.get("tiled", False),
        space=(("tokens", (16, 8, 32)),),
        factory="tiled_prefill_conv",
        name="gdn.cuda.prefill:tiled-conv-selected",
    ),
    Implementation(
        "gdn_conv_prepare",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="prefill",
        factory="conv_prepare",
        space=(("tokens", (8, 4, 16)),),
        name="gdn.cuda.prefill:conv-prepare",
    ),
    Implementation(
        "gdn_chunk_factors",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="prefill",
        factory="chunk_factors",
        space=(("threads", (128, 64, 256)), ("blocked_inverse", (True, False))),
        name="gdn.cuda.prefill:chunk-factors",
    ),
    Implementation(
        "gdn_chunk_recurrent",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="prefill",
        factory="chunk_recurrent",
        space=(
            ("value_tile", (32, 16, 64)),
            ("threads", (128, 64, 256)),
            ("stages", (1, 2)),
        ),
        name="gdn.cuda.prefill:chunk-recurrent",
    ),
    Implementation(
        "gdn_chunk_recurrent_int8",
        "akas.ops.gdn.cuda",
        "block-fp8",
        phase="prefill",
        factory="chunk_recurrent_int8",
        space=(
            ("value_tile", (32, 16, 64)),
            ("threads", (128, 64, 256)),
            ("stages", (1, 2)),
        ),
        name="gdn.cuda.prefill:chunk-recurrent-int8",
    ),
    Implementation(
        "gdn_scan",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="prefill",
        required=("slots", "chunk"),
        factory="prefill_scan",
        name="gdn.cuda.prefill",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="verification",
        required=("slots", "chunk"),
        factory="journal_conv",
        name="gdn.cuda.verification",
    ),
    Implementation(
        "gdn_scan",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="verification",
        required=("slots", "chunk"),
        factory="journal_scan",
        name="gdn.cuda.verification",
    ),
    Implementation(
        "restore",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="verification",
        required=("slots", "chunk"),
        factory="journal_restore",
        name="gdn.cuda.verification",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.kernel",
        "block-fp8",
        priority=30,
        required=("full_checkpoints",),
        factory="journal_conv",
        name="gdn.cuda.verification",
    ),
    Implementation(
        "gdn_scan",
        "akas.ops.gdn.kernel",
        "block-fp8",
        priority=30,
        required=("full_checkpoints",),
        factory="journal_scan",
        name="gdn.cuda.verification",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="commit",
        required=("slots", "chunk"),
        factory="prefill_conv",
        name="gdn.cuda.prefill",
    ),
    Implementation(
        "gdn_scan",
        "akas.ops.gdn.kernel",
        "block-fp8",
        phase="commit",
        required=("slots", "chunk"),
        factory="prefill_scan",
        name="gdn.cuda.prefill",
    ),
    Implementation(
        "restore",
        "akas.ops.gdn.kernel",
        "block-fp8",
        priority=30,
        required=("full_checkpoints",),
        factory="restore",
        name="gdn.restore",
    ),
    Implementation(
        "conv_commit",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("dtype", "float16"),),
        factory="conv_commit_f16",
        name="gdn.verification",
    ),
    Implementation(
        "defer_accept",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        factory="defer_accept",
        name="gdn.verification",
    ),
    Implementation(
        "defer_clear",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        factory="defer_clear",
        name="gdn.verification",
    ),
    Implementation(
        "gdn_deferred",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("webgpu_tile", 8),),
        factory="gdn_deferred",
        name="gdn.verification",
    ),
    Implementation(
        "gdn_materialize",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("webgpu_tile", 8),),
        factory="gdn_materialize",
        name="gdn.verification",
    ),
    Implementation(
        "gdn_conv",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("dtype", "float16"),),
        factory="mapped_conv_f16",
        name="gdn.cuda.bf16_batch",
    ),
    Implementation(
        "gdn_prepare",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("dtype", "float16"),),
        factory="mapped_prepare_f16",
        name="gdn.cuda.bf16_batch",
    ),
    Implementation(
        "gdn_norm",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("dtype", "float16"),),
        factory="mapped_norm_f16",
        name="gdn.cuda.bf16_batch",
    ),
    Implementation(
        "gdn_scan",
        "akas.ops.gdn.kernel",
        "bf16",
        provider="webgpu",
        defaults=(("webgpu_tile", 8),),
        semantic_keys=("slots", "chunk", "pool", "heads", "d", "commit"),
        factory="mapped_scan",
        name="gdn.cuda.bf16_batch",
    ),
)

IMPLEMENTATIONS += tuple(
    Implementation(
        kind,
        "akas.ops.gdn.kernel",
        "reference",
        provider=provider,
        defaults=(("dtype", "float32"),)
        + (
            (("webgpu_tile", 8),) if kind == "gdn_scan" and provider == "webgpu" else ()
        ),
        factory=factory,
        name=f"gdn.{provider}.reference",
    )
    for provider in ("cuda", "webgpu")
    for kind, factory in (
        ("gdn_conv", "mapped_conv_f16"),
        ("gdn_prepare", "mapped_prepare_f16"),
        ("gdn_norm", "mapped_norm_f16"),
        ("gdn_scan", "mapped_scan"),
    )
)


# HIP reuses the portable WebGPU implementation contracts. Registration keeps
# provider-specific routing and schedule identities while Tensor's shared SIMT
# lowering owns code generation.
SHARED_KERNELS = {}
HIP_DIRECT_KERNELS = {}


def _hip_implementations():
    from dataclasses import replace

    family = __name__.rsplit(".", 1)[0]
    result = []
    for item in IMPLEMENTATIONS:
        if item.provider != "webgpu":
            continue
        source = item.module_name.rsplit(".", 1)[-1]
        shared = SHARED_KERNELS.get(item.factory, item.factory)
        direct = HIP_DIRECT_KERNELS.get(item.factory)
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


IMPLEMENTATIONS += _hip_implementations()
