"""Automatic weight/graph sharding for canonical tensor-parallel blocks.

Supported rewrites are LFM2-style short convolution, attention head sharding,
and GDN head/channel sharding. Each pass also emits a per-rank weight shard map
for checkpoint upload. Unsupported layouts fail closed.
"""

from dataclasses import dataclass
from math import prod

from akas.checkpoints.upload import WeightShard
from akas.graph import Graph
from akas.parallel import Parallelism, ParallelPlan
from tensor.runtime.communication import Movement, buffer_nbytes


_PROJECTION_KINDS = frozenset(
    {
        "split_linear",
        "linear",
        "bf16_linear",
        "fp8_linear",
        "quantized_projection",
    }
)
_BLOCKS = frozenset({"short_conv", "attention", "gdn"})


@dataclass(frozen=True)
class ShardedGraph:
    graph: Graph
    weight_shards: dict[str, WeightShard]
    parallelism: Parallelism


@dataclass(frozen=True)
class ShardSpec:
    """Compiler-owned sharding recipe for canonical model blocks."""

    parallelism: Parallelism
    blocks: tuple[str, ...] = ("short_conv",)

    def __post_init__(self):
        if not isinstance(self.parallelism, Parallelism):
            raise TypeError("shard spec needs a Parallelism")
        blocks = tuple(self.blocks)
        if not blocks or any(block not in _BLOCKS for block in blocks):
            raise ValueError(f"unsupported sharding blocks: {blocks}")
        object.__setattr__(self, "blocks", blocks)

    def apply(self, graph):
        if not isinstance(graph, Graph):
            raise TypeError("sharding needs an AKAS Graph")
        return shard_graph(graph, self)


def _base(graph, name):
    if name not in graph.buffers:
        raise ValueError(f"unknown graph buffer: {name}")
    return graph.buffers[name].alias_of or name


def _argument(call, name, position):
    if name in call.bindings:
        return call.bindings[name]
    if len(call.arguments) > position:
        return call.arguments[position]
    return None


def _projection_parts(call):
    """Return (input, weight, output, scales) for a canonical projection."""
    if call.kind not in _PROJECTION_KINDS:
        return None
    if call.kind == "fp8_linear":
        if call.bindings:
            if call.bindings.get("activation_scales") is not None:
                raise NotImplementedError("prequantized FP8 projection sharding")
            x = call.bindings.get("x")
            w = call.bindings.get("w")
            out = call.bindings.get("out")
            scales = call.bindings.get("scales") or call.bindings.get("weight_scales")
        else:
            args = call.arguments
            if len(args) > 4:
                raise NotImplementedError("prequantized FP8 projection sharding")
            if len(args) == 4:
                x, w, scales, out = args
            else:
                return None
        if x is None or w is None or out is None:
            return None
        if scales is None:
            raise ValueError("FP8 projection is missing weight scales")
        return x, w, out, scales
    if call.kind == "quantized_projection":
        args = call.arguments
        if len(args) == 4:
            return args[0], args[1], args[3], args[2]
        if len(args) == 3:
            return args[0], args[1], args[2], None
        return None
    if call.bindings:
        x = call.bindings.get("x")
        w = call.bindings.get("w")
        out = call.bindings.get("out")
    else:
        x = w = out = None
        if len(call.arguments) >= 3:
            x, w, out = call.arguments[0], call.arguments[1], call.arguments[-1]
    if x is None or w is None or out is None:
        return None
    return x, w, out, None


def _projection_producer(graph, calls, target):
    matches = []
    for index, call in enumerate(calls):
        parts = _projection_parts(call)
        if parts is not None and _base(graph, parts[2]) == target:
            matches.append((index, call, parts))
        elif call.kind == "quantized_projection" and any(
            _base(graph, name) == target for name in _call_outputs(graph, call)
        ):
            raise NotImplementedError("quantized projection sharding")
    if len(matches) != 1:
        raise ValueError(f"expected one projection producer for {target}")
    return matches[0]


def _projection_consumer(graph, calls, target):
    matches = []
    for index, call in enumerate(calls):
        parts = _projection_parts(call)
        if parts is not None and _base(graph, parts[0]) == target:
            matches.append((index, call, parts))
        elif call.kind == "quantized_projection" and any(
            _base(graph, name) == target for name in _call_outputs(graph, call)
        ):
            raise NotImplementedError("quantized projection sharding")
    if len(matches) != 1:
        raise ValueError(f"expected one projection consumer for {target}")
    return matches[0]


def _set_last_dimension(graph, base, old, new):
    for name, spec in tuple(graph.buffers.items()):
        if name != base and spec.alias_of != base:
            continue
        if not spec.shape:
            raise ValueError(f"unexpected sharded buffer shape: {name}")
        if spec.shape[-1] == old:
            shape = (*spec.shape[:-1], new)
        elif len(spec.shape) == 1 and spec.shape[0] % old == 0:
            shape = (spec.shape[0] // old * new,)
        else:
            raise ValueError(f"unexpected sharded buffer shape: {name}")
        graph.replace_buffer(name, shape=shape)


def _set_axis_dimension(graph, name, axis, old, new):
    spec = graph.buffers[name]
    if len(spec.shape) <= axis or spec.shape[axis] != old:
        raise ValueError(f"unexpected sharded buffer shape: {name}")
    shape = list(spec.shape)
    shape[axis] = new
    graph.replace_buffer(name, shape=tuple(shape))


def _shard_weight(
    graph,
    name,
    axis,
    ranges,
    weight_shards,
    *,
    graph_shape,
    weight_shape,
):
    spec = graph.buffers[name]
    graph_shape = tuple(graph_shape)
    weight_shape = tuple(weight_shape)
    new_shape = list(graph_shape)
    new_shape[axis] = sum(end - start for start, end in ranges)
    if len(spec.shape) == 1:
        if prod(graph_shape) != spec.shape[0]:
            raise ValueError(f"unexpected sharded weight storage: {name}")
        graph.replace_buffer(name, shape=(prod(new_shape),))
    elif tuple(spec.shape) == graph_shape:
        graph.replace_buffer(name, shape=tuple(new_shape))
    else:
        raise ValueError(f"unexpected sharded weight storage: {name}")
    weight_shards[name] = WeightShard(
        axis=axis, ranges=tuple(ranges), shape=weight_shape
    )


def _shard_projection(
    graph,
    call,
    parts,
    axis,
    ranges,
    weight_shards,
    weight_shape,
):
    if (
        call.kind == "quantized_projection"
        or call.parameters.get("weight_parts") is not None
    ):
        raise NotImplementedError("packed or quantized projection sharding")
    if any(key in call.parameters for key in ("ggml", "type")):
        raise NotImplementedError("packed projection sharding")
    if call.parameters.get("parts", call.parameters.get("partitions", 1)) not in (
        1,
        None,
    ):
        raise NotImplementedError("split projection sharding")
    weight_shape = tuple(weight_shape)
    _shard_weight(
        graph,
        parts[1],
        axis,
        ranges,
        weight_shards,
        graph_shape=weight_shape,
        weight_shape=weight_shape,
    )
    scales = parts[3]
    if scales is None:
        return
    if len(weight_shape) != 2:
        raise NotImplementedError("FP8 scales require a matrix weight")
    if any(start % 128 or end % 128 for start, end in ranges):
        raise ValueError("FP8 scale sharding needs 128-aligned ranges")
    scale_shape = tuple((extent + 127) // 128 for extent in weight_shape)
    scale_ranges = tuple((start // 128, end // 128) for start, end in ranges)
    _shard_weight(
        graph,
        scales,
        axis,
        scale_ranges,
        weight_shards,
        graph_shape=scale_shape,
        weight_shape=scale_shape,
    )


def _replace_parameters(call, updates):
    from dataclasses import replace

    return replace(call, parameters={**call.parameters, **updates})


def _apply_insertions(graph, parallelism, insertions):
    plan = ParallelPlan(graph, parallelism)
    for after, movement, output_name in sorted(
        insertions, key=lambda item: item[0], reverse=True
    ):
        plan = plan.with_movement(after, movement, output_name)
    return plan.graph


def shard_short_conv(graph, parallelism):
    """Shard LFM2-style short-convolution blocks along channels."""
    if not isinstance(graph, Graph):
        raise TypeError("sharding needs an AKAS Graph")
    if not isinstance(parallelism, Parallelism):
        raise TypeError("sharding needs a Parallelism")
    shard_index = parallelism.group.index(parallelism.rank)
    shards = len(parallelism.group)
    calls = graph.take_calls()
    insertions = []
    weight_shards = {}
    try:
        if any(call.kind == "conv_verify" for call in calls):
            raise NotImplementedError("verified short-convolution TP sharding")
        for index, call in enumerate(calls):
            if call.kind not in ("conv", "conv_verify"):
                continue
            parameters = call.parameters
            channels = parameters.get("c")
            if type(channels) is not int or channels < 1:
                raise ValueError("short convolution needs a channel count")
            if channels % shards:
                raise ValueError("short convolution channels must divide across TP")
            local = channels // shards
            begin = shard_index * local
            end = begin + local
            x = _argument(call, "x", 0)
            conv_weight = _argument(call, "w", 1)
            state = _argument(call, "state", 2)
            if call.kind == "conv_verify":
                journal = _argument(call, "journal", 3)
                out = _argument(call, "out", 4)
            else:
                journal = call.bindings.get("journal")
                out = _argument(call, "out", 3)
            if x is None or conv_weight is None or state is None or out is None:
                raise ValueError("unsupported short convolution call layout")
            producer_index, producer, producer_parts = _projection_producer(
                graph, calls, _base(graph, x)
            )
            consumer_index, consumer, consumer_parts = _projection_consumer(
                graph, calls, _base(graph, out)
            )
            if producer_index >= index or consumer_index <= index:
                raise ValueError("short convolution projections are out of order")
            if producer.parameters.get("parts", 1) != 1:
                raise NotImplementedError("split short-conv input projections")
            if consumer.parameters.get("parts", 1) != 1:
                raise NotImplementedError("split short-conv output projections")
            if any(
                key in call_.parameters
                for call_ in (producer, consumer)
                for key in ("ggml", "type")
            ):
                raise NotImplementedError("packed short-conv sharding")
            if producer.parameters.get("o") != 3 * channels:
                raise ValueError("unexpected short-conv input projection geometry")
            if (
                consumer.parameters.get("k") != channels
                or consumer.parameters.get("o") != channels
            ):
                raise ValueError("unexpected short-conv output projection geometry")

            in_weight = producer_parts[1]
            out_weight = consumer_parts[1]
            in_shape = (
                graph.buffers[in_weight].shape
                if len(graph.buffers[in_weight].shape) == 2
                else (3 * channels, channels)
            )
            out_shape = (
                graph.buffers[out_weight].shape
                if len(graph.buffers[out_weight].shape) == 2
                else (channels, channels)
            )
            if in_shape != (3 * channels, channels):
                raise ValueError("unexpected short-conv input projection weight")
            if out_shape != (channels, channels):
                raise ValueError("unexpected short-conv output projection weight")
            conv_spec = graph.buffers[conv_weight]
            if conv_spec.shape[0] != channels and conv_spec.shape != (
                channels * parameters.get("length", 1),
            ):
                raise ValueError("unexpected short-conv convolution weight")
            conv_shape = (
                conv_spec.shape
                if len(conv_spec.shape) > 1
                else (channels, parameters.get("length", 1))
            )

            _set_last_dimension(graph, _base(graph, x), 3 * channels, 3 * local)
            _set_last_dimension(graph, _base(graph, out), channels, local)
            _set_last_dimension(graph, _base(graph, state), channels, local)
            if journal is not None:
                _set_last_dimension(graph, _base(graph, journal), channels, local)
            _shard_projection(
                graph,
                producer,
                producer_parts,
                0,
                (
                    (begin, end),
                    (channels + begin, channels + end),
                    (2 * channels + begin, 2 * channels + end),
                ),
                weight_shards,
                in_shape,
            )
            _shard_projection(
                graph,
                consumer,
                consumer_parts,
                1,
                ((begin, end),),
                weight_shards,
                out_shape,
            )
            _shard_weight(
                graph,
                conv_weight,
                0,
                ((begin, end),),
                weight_shards,
                graph_shape=(
                    conv_shape if len(conv_spec.shape) == 1 else conv_spec.shape
                ),
                weight_shape=conv_shape,
            )

            calls[producer_index] = _replace_parameters(
                producer,
                {
                    "o": 3 * local,
                    **(
                        {"output_stride": 3 * local}
                        if "output_stride" in producer.parameters
                        else {}
                    ),
                },
            )
            calls[index] = _replace_parameters(call, {"c": local})
            calls[consumer_index] = _replace_parameters(consumer, {"k": local})
            output_name = _base(graph, consumer_parts[2])
            output_spec = graph.buffers[output_name]
            movement = Movement(
                "all_reduce",
                buffer_nbytes(output_spec.shape, output_spec.dtype),
                output_spec.dtype,
                parallelism.world_size,
                group=parallelism.group,
            )
            insertions.append((consumer_index + 1, movement, output_name))
    finally:
        graph.replace_calls(calls)
    graph = _apply_insertions(graph, parallelism, insertions)
    return ShardedGraph(graph, weight_shards, parallelism)


def _cache_parts(call):
    if call.bindings:
        return tuple(
            call.bindings.get(name)
            for name in ("keys", "values", "kc", "vc", "ks", "vs")
        )
    args = call.arguments
    if len(args) < 6:
        return None
    return args[0], args[1], args[2], args[3], args[4], args[5]


def _find_cache_write(calls, kc, vc):
    for index, call in enumerate(calls):
        if call.kind not in ("cache_write", "seal"):
            continue
        parts = _cache_parts(call)
        if parts is None:
            continue
        if parts[2] == kc and parts[3] == vc:
            return index, call, parts
    raise ValueError("attention cache write not found")


def _call_outputs(graph, call):
    from akas.ops.planning import graph_outputs

    outputs = graph_outputs(call, contract=graph.contract)
    if outputs is not None:
        return outputs
    if call.kind == "rope":
        value = _argument(call, "out", 1)
        return () if value is None else (value,)
    if call.kind in ("rms", "rms_norm", "norm"):
        value = _argument(call, "out", 2)
        return () if value is None else (value,)
    return ()


def _producer_for(graph, calls, target):
    matches = []
    for index, call in enumerate(calls):
        outputs = _call_outputs(graph, call)
        if any(_base(graph, name) == target for name in outputs):
            matches.append((index, call))
    if len(matches) != 1:
        raise ValueError(f"expected one producer for {target}")
    return matches[0]


def _trace_projection(graph, calls, target):
    """Trace a head tensor through canonical normalization/RoPE producers."""
    chain = []
    current = target
    for _ in range(8):
        index, call = _producer_for(graph, calls, current)
        parts = _projection_parts(call)
        if parts is not None:
            return index, call, parts, chain
        if call.kind == "rope":
            value = _argument(call, "x", 0)
            kind = "rope"
        elif call.kind in ("rms", "rms_norm", "norm"):
            value = _argument(call, "x", 0)
            kind = "norm"
        else:
            raise NotImplementedError(
                f"unsupported attention projection chain: {call.kind}"
            )
        if value is None:
            raise ValueError(f"unsupported {call.kind} layout")
        chain.append((index, call, kind, current))
        current = _base(graph, value)
    raise ValueError("attention projection chain is too deep")


def _shard_head_buffer(graph, base, old_heads, local_heads, depth):
    old = old_heads * depth
    new = local_heads * depth
    for name, spec in tuple(graph.buffers.items()):
        if name != base and spec.alias_of != base:
            continue
        if not spec.shape:
            raise ValueError(f"unexpected sharded buffer shape: {name}")
        if spec.shape[-1] == old:
            shape = (*spec.shape[:-1], new)
        elif len(spec.shape) >= 2 and spec.shape[-2:] == (old_heads, depth):
            shape = (*spec.shape[:-2], local_heads, depth)
        elif len(spec.shape) == 1 and spec.shape[0] % old == 0:
            shape = (spec.shape[0] // old * new,)
        else:
            raise ValueError(f"unexpected sharded buffer shape: {name}")
        graph.replace_buffer(name, shape=shape)


def _shard_head_chain(graph, calls, chain, old_heads, local_heads, depth):
    for index, call, kind, target in chain:
        if kind == "rope":
            if call.parameters.get("h") != old_heads:
                raise ValueError("unexpected RoPE head geometry")
            if call.parameters.get("d") != depth:
                raise ValueError("unexpected RoPE head dimension")
            _shard_head_buffer(graph, target, old_heads, local_heads, depth)
            calls[index] = _replace_parameters(call, {"h": local_heads})
            continue
        p = call.parameters
        if p.get("c") != depth:
            raise NotImplementedError("only per-head attention normalization shards")
        rows = p.get("r")
        if type(rows) is not int or rows % old_heads:
            raise ValueError("unexpected normalization rows")
        _shard_head_buffer(graph, target, old_heads, local_heads, depth)
        calls[index] = _replace_parameters(call, {"r": rows // old_heads * local_heads})


def shard_attention(graph, parallelism):
    """Shard canonical attention blocks along query and KV heads."""
    if not isinstance(graph, Graph):
        raise TypeError("sharding needs an AKAS Graph")
    if not isinstance(parallelism, Parallelism):
        raise TypeError("sharding needs a Parallelism")
    shard_index = parallelism.group.index(parallelism.rank)
    shards = len(parallelism.group)
    calls = graph.take_calls()
    insertions = []
    weight_shards = {}
    try:
        for index, call in enumerate(calls):
            if call.kind != "attention":
                continue
            p = call.parameters
            heads, kv_heads, depth = p.get("h"), p.get("kh"), p.get("d")
            if not all(
                type(value) is int and value > 0 for value in (heads, kv_heads, depth)
            ):
                raise ValueError("attention sharding needs h, kh, and d")
            if p.get("kv_dtype", "float32") not in ("float16", "float32", "bfloat16"):
                raise NotImplementedError("quantized attention cache sharding")
            if heads % shards or kv_heads % shards:
                raise ValueError("attention heads must divide across TP")
            local_heads = heads // shards
            local_kv = kv_heads // shards
            q_begin, q_end = (
                shard_index * local_heads * depth,
                (shard_index + 1) * local_heads * depth,
            )
            kv_begin, kv_end = (
                shard_index * local_kv * depth,
                (shard_index + 1) * local_kv * depth,
            )
            q = _argument(call, "q", 0)
            kc = _argument(call, "kc", 1)
            vc = _argument(call, "vc", 2)
            ks = _argument(call, "ks", 3)
            vs = _argument(call, "vs", 4)
            out = _argument(call, "out", 5)
            if any(value is None for value in (q, kc, vc, ks, vs, out)):
                raise ValueError("unsupported attention call layout")
            q_index, q_call, q_parts, q_chain = _trace_projection(
                graph, calls, _base(graph, q)
            )
            cache_index, cache_call, cache_parts = _find_cache_write(calls, kc, vc)
            k_name, v_name = cache_parts[0], cache_parts[1]
            k_index, k_call, k_parts, k_chain = _trace_projection(
                graph, calls, _base(graph, k_name)
            )
            v_index, v_call, v_parts, v_chain = _trace_projection(
                graph, calls, _base(graph, v_name)
            )
            o_index, o_call, o_parts = _projection_consumer(
                graph, calls, _base(graph, out)
            )
            for label, projection in (
                ("query", q_call),
                ("key", k_call),
                ("value", v_call),
                ("output", o_call),
            ):
                if (
                    projection.kind == "quantized_projection"
                    and projection.parameters.get("weight_parts") is None
                ):
                    raise NotImplementedError(f"unsupported {label} projection")
                if any(key in projection.parameters for key in ("ggml", "type")):
                    raise NotImplementedError("packed attention sharding")
            if q_call.parameters.get("o") != heads * depth:
                raise ValueError("unexpected query projection geometry")
            if k_call.parameters.get("o") != kv_heads * depth:
                raise ValueError("unexpected key projection geometry")
            if v_call.parameters.get("o") != kv_heads * depth:
                raise ValueError("unexpected value projection geometry")
            if o_call.parameters.get("k") != heads * depth:
                raise ValueError("unexpected output projection geometry")

            _shard_projection(
                graph,
                q_call,
                q_parts,
                0,
                ((q_begin, q_end),),
                weight_shards,
                (heads * depth, q_call.parameters["k"]),
            )
            _shard_projection(
                graph,
                k_call,
                k_parts,
                0,
                ((kv_begin, kv_end),),
                weight_shards,
                (kv_heads * depth, k_call.parameters["k"]),
            )
            _shard_projection(
                graph,
                v_call,
                v_parts,
                0,
                ((kv_begin, kv_end),),
                weight_shards,
                (kv_heads * depth, v_call.parameters["k"]),
            )
            _shard_projection(
                graph,
                o_call,
                o_parts,
                1,
                ((q_begin, q_end),),
                weight_shards,
                (o_call.parameters["o"], heads * depth),
            )
            _shard_head_chain(graph, calls, q_chain, heads, local_heads, depth)
            _shard_head_chain(graph, calls, k_chain, kv_heads, local_kv, depth)
            _shard_head_chain(graph, calls, v_chain, kv_heads, local_kv, depth)
            _shard_head_buffer(
                graph, _base(graph, q_parts[2]), heads, local_heads, depth
            )
            _shard_head_buffer(
                graph, _base(graph, k_parts[2]), kv_heads, local_kv, depth
            )
            _shard_head_buffer(
                graph, _base(graph, v_parts[2]), kv_heads, local_kv, depth
            )
            _shard_head_buffer(graph, _base(graph, out), heads, local_heads, depth)
            for state in (kc, vc, ks, vs):
                _set_axis_dimension(graph, state, 1, kv_heads, local_kv)

            calls[q_index] = _replace_parameters(
                q_call,
                {
                    "o": local_heads * depth,
                    **(
                        {"output_stride": local_heads * depth}
                        if "output_stride" in q_call.parameters
                        else {}
                    ),
                },
            )
            calls[k_index] = _replace_parameters(
                k_call,
                {
                    "o": local_kv * depth,
                    **(
                        {"output_stride": local_kv * depth}
                        if "output_stride" in k_call.parameters
                        else {}
                    ),
                },
            )
            calls[v_index] = _replace_parameters(
                v_call,
                {
                    "o": local_kv * depth,
                    **(
                        {"output_stride": local_kv * depth}
                        if "output_stride" in v_call.parameters
                        else {}
                    ),
                },
            )
            calls[cache_index] = _replace_parameters(
                cache_call, {"h": local_heads, "kh": local_kv}
            )
            calls[index] = _replace_parameters(call, {"h": local_heads, "kh": local_kv})
            calls[o_index] = _replace_parameters(o_call, {"k": local_heads * depth})
            output_name = _base(graph, o_parts[2])
            output_spec = graph.buffers[output_name]
            movement = Movement(
                "all_reduce",
                buffer_nbytes(output_spec.shape, output_spec.dtype),
                output_spec.dtype,
                parallelism.world_size,
                group=parallelism.group,
            )
            insertions.append((o_index + 1, movement, output_name))
    finally:
        graph.replace_calls(calls)
    graph = _apply_insertions(graph, parallelism, insertions)
    return ShardedGraph(graph, weight_shards, parallelism)


def shard_gdn(graph, parallelism):
    """Shard canonical GDN blocks along value heads."""
    if not isinstance(graph, Graph):
        raise TypeError("sharding needs an AKAS Graph")
    if not isinstance(parallelism, Parallelism):
        raise TypeError("sharding needs a Parallelism")
    shard_index = parallelism.group.index(parallelism.rank)
    shards = len(parallelism.group)
    calls = graph.take_calls()
    insertions = []
    weight_shards = {}
    try:
        if any(call.kind.startswith("gdn_chunk_") for call in calls):
            raise NotImplementedError("chunked GDN sharding")
        if any(
            call.kind in ("gdn_conv", "gdn_scan")
            and (
                call.parameters.get("commit") is False
                or call.parameters.get("full_checkpoints")
            )
            for call in calls
        ):
            raise NotImplementedError("verified GDN sharding")
        for index, call in enumerate(calls):
            if call.kind != "gdn_conv":
                continue
            channels = call.parameters.get("channels")
            projection = call.parameters.get("projection")
            projected = _argument(call, "x", 0)
            conv_weight = _argument(call, "w", 1)
            history = _argument(call, "state", 4)
            conv = _argument(call, "out", 5)
            if any(
                value is None
                for value in (
                    channels,
                    projection,
                    projected,
                    conv_weight,
                    history,
                    conv,
                )
            ):
                raise ValueError("unsupported GDN convolution layout")
            prepare = next(
                (
                    (i, candidate, _argument(candidate, "conv", 0))
                    for i, candidate in enumerate(calls)
                    if candidate.kind == "gdn_prepare"
                    and _base(graph, _argument(candidate, "conv", 0))
                    == _base(graph, conv)
                ),
                None,
            )
            if prepare is None:
                raise ValueError("GDN prepare call not found")
            prepare_index, prepare_call, _ = prepare
            pp = prepare_call.parameters
            value_heads = pp.get("heads")
            key_heads = pp.get("key_heads")
            key_dim = pp.get("d")
            if not all(
                type(value) is int and value > 0
                for value in (value_heads, key_heads, key_dim)
            ):
                raise ValueError("GDN sharding needs heads, key_heads, and d")
            if value_heads % key_heads:
                raise NotImplementedError(
                    "GDN value heads must be a multiple of key heads"
                )
            if key_heads % shards or value_heads % shards:
                raise ValueError("GDN heads must divide across TP")
            local_heads = value_heads // shards
            local_key_heads = key_heads // shards
            value_dim = (channels - 2 * key_heads * key_dim) // value_heads
            if (
                value_dim < 1
                or 2 * key_heads * key_dim + value_heads * value_dim != channels
            ):
                raise ValueError("invalid GDN channel layout")
            if key_dim != value_dim:
                raise NotImplementedError("GDN key/value dimensions must match")
            begin = shard_index * local_heads
            end = begin + local_heads
            key_begin = shard_index * local_key_heads
            key_end = key_begin + local_key_heads
            local_channels = 2 * local_key_heads * key_dim + local_heads * value_dim
            local_projection = (
                local_channels + local_heads * value_dim + 2 * local_heads
            )
            if projection != channels + value_heads * value_dim + 2 * value_heads:
                raise ValueError("unexpected GDN projection layout")

            projected_name = _argument(prepare_call, "proj", 1)
            dt_name = _argument(prepare_call, "dt", 2)
            a_name = _argument(prepare_call, "A", 3)
            q_name = _argument(prepare_call, "q", 4)
            k_name = _argument(prepare_call, "k", 5)
            v_name = _argument(prepare_call, "v", 6)
            g_name = _argument(prepare_call, "g", 7)
            beta_name = _argument(prepare_call, "beta", 8)
            if any(
                value is None
                for value in (
                    projected_name,
                    dt_name,
                    a_name,
                    q_name,
                    k_name,
                    v_name,
                    g_name,
                    beta_name,
                )
            ):
                raise ValueError("unsupported GDN prepare layout")
            producer_index, producer, producer_parts = _projection_producer(
                graph, calls, _base(graph, projected_name)
            )
            scan = next(
                (
                    (i, candidate)
                    for i, candidate in enumerate(calls)
                    if candidate.kind == "gdn_scan"
                    and _base(graph, _argument(candidate, "q", 0))
                    == _base(graph, q_name)
                ),
                None,
            )
            if scan is None:
                raise ValueError("GDN scan call not found")
            scan_index, scan_call = scan
            matrix = _argument(scan_call, "state", 7)
            recurrent = _argument(scan_call, "out", 8)
            if matrix is None or recurrent is None:
                raise ValueError("unsupported GDN scan layout")
            norm = next(
                (
                    (i, candidate)
                    for i, candidate in enumerate(calls)
                    if candidate.kind == "gdn_norm"
                    and _base(graph, _argument(candidate, "proj", 1))
                    == _base(graph, projected_name)
                ),
                None,
            )
            if norm is None:
                raise ValueError("GDN norm call not found")
            norm_index, norm_call = norm
            normalized = _argument(norm_call, "out", 3)
            norm_weight = _argument(norm_call, "w", 2)
            if normalized is None or norm_weight is None:
                raise ValueError("unsupported GDN norm layout")
            consumer_index, consumer, consumer_parts = _projection_consumer(
                graph, calls, _base(graph, normalized)
            )
            if any(
                key in call_.parameters
                for call_ in (producer, consumer)
                for key in ("ggml", "type", "weight_parts")
            ):
                raise NotImplementedError("packed GDN sharding")
            if producer.parameters.get("o") != projection:
                raise ValueError("unexpected GDN input projection geometry")
            if consumer.parameters.get("k") != value_heads * value_dim:
                raise ValueError("unexpected GDN output projection geometry")

            _shard_projection(
                graph,
                producer,
                producer_parts,
                0,
                (
                    (key_begin * key_dim, key_end * key_dim),
                    (
                        key_heads * key_dim + key_begin * key_dim,
                        key_heads * key_dim + key_end * key_dim,
                    ),
                    (
                        2 * key_heads * key_dim + begin * value_dim,
                        2 * key_heads * key_dim + end * value_dim,
                    ),
                    (
                        2 * key_heads * key_dim
                        + value_heads * value_dim
                        + begin * value_dim,
                        2 * key_heads * key_dim
                        + value_heads * value_dim
                        + end * value_dim,
                    ),
                    (
                        2 * key_heads * key_dim + 2 * value_heads * value_dim + begin,
                        2 * key_heads * key_dim + 2 * value_heads * value_dim + end,
                    ),
                    (
                        2 * key_heads * key_dim
                        + 2 * value_heads * value_dim
                        + value_heads
                        + begin,
                        2 * key_heads * key_dim
                        + 2 * value_heads * value_dim
                        + value_heads
                        + end,
                    ),
                ),
                weight_shards,
                (projection, producer.parameters["k"]),
            )
            _shard_projection(
                graph,
                consumer,
                consumer_parts,
                1,
                ((begin * value_dim, end * value_dim),),
                weight_shards,
                (consumer.parameters["o"], value_heads * value_dim),
            )
            _shard_weight(
                graph,
                conv_weight,
                0,
                (
                    (key_begin * key_dim, key_end * key_dim),
                    (
                        key_heads * key_dim + key_begin * key_dim,
                        key_heads * key_dim + key_end * key_dim,
                    ),
                    (
                        2 * key_heads * key_dim + begin * value_dim,
                        2 * key_heads * key_dim + end * value_dim,
                    ),
                ),
                weight_shards,
                graph_shape=graph.buffers[conv_weight].shape,
                weight_shape=(
                    graph.buffers[conv_weight].shape
                    if len(graph.buffers[conv_weight].shape) > 1
                    else (channels, 4)
                ),
            )
            for name in (dt_name, a_name):
                _shard_weight(
                    graph,
                    name,
                    0,
                    ((begin, end),),
                    weight_shards,
                    graph_shape=graph.buffers[name].shape,
                    weight_shape=(value_heads,),
                )
            _set_last_dimension(
                graph, _base(graph, projected_name), projection, local_projection
            )
            _set_last_dimension(graph, _base(graph, conv), channels, local_channels)
            _set_axis_dimension(graph, history, 1, channels, local_channels)
            for name in (q_name, k_name, v_name):
                _set_axis_dimension(graph, name, 1, value_heads, local_heads)
            for name in (g_name, beta_name):
                _set_axis_dimension(graph, name, 1, value_heads, local_heads)
            _set_axis_dimension(graph, matrix, 1, value_heads, local_heads)
            _set_axis_dimension(graph, recurrent, 1, value_heads, local_heads)
            _set_last_dimension(
                graph,
                _base(graph, normalized),
                value_heads * value_dim,
                local_heads * value_dim,
            )

            calls[producer_index] = _replace_parameters(
                producer,
                {
                    "o": local_projection,
                    **(
                        {"output_stride": local_projection}
                        if "output_stride" in producer.parameters
                        else {}
                    ),
                },
            )
            calls[index] = _replace_parameters(
                call,
                {"channels": local_channels, "projection": local_projection},
            )
            calls[prepare_index] = _replace_parameters(
                prepare_call,
                {
                    "heads": local_heads,
                    "key_heads": local_key_heads,
                    "channels": local_channels,
                    "projection": local_projection,
                },
            )
            calls[scan_index] = _replace_parameters(scan_call, {"heads": local_heads})
            calls[norm_index] = _replace_parameters(
                norm_call,
                {
                    "heads": local_heads,
                    "channels": local_channels,
                    "projection": local_projection,
                },
            )
            calls[consumer_index] = _replace_parameters(
                consumer, {"k": local_heads * value_dim}
            )
            output_name = _base(graph, consumer_parts[2])
            output_spec = graph.buffers[output_name]
            movement = Movement(
                "all_reduce",
                buffer_nbytes(output_spec.shape, output_spec.dtype),
                output_spec.dtype,
                parallelism.world_size,
                group=parallelism.group,
            )
            insertions.append((consumer_index + 1, movement, output_name))
    finally:
        graph.replace_calls(calls)
    graph = _apply_insertions(graph, parallelism, insertions)
    return ShardedGraph(graph, weight_shards, parallelism)


def shard_graph(graph, spec):
    if not isinstance(spec, ShardSpec):
        raise TypeError("sharding needs a ShardSpec")
    weight_shards = {}
    for block in spec.blocks:
        if block == "short_conv":
            result = shard_short_conv(graph, spec.parallelism)
        elif block == "attention":
            result = shard_attention(graph, spec.parallelism)
        else:
            result = shard_gdn(graph, spec.parallelism)
        graph = result.graph
        for name, shard in result.weight_shards.items():
            if name in weight_shards and weight_shards[name] != shard:
                raise ValueError(f"conflicting shards for {name}")
            weight_shards[name] = shard
    return ShardedGraph(graph, weight_shards, spec.parallelism)


def apply_sharding(graph, shard):
    if shard is None:
        return ShardedGraph(graph, {}, None)
    if isinstance(shard, ShardSpec):
        return shard.apply(graph)
    if callable(shard):
        result = shard(graph)
        if isinstance(result, ShardedGraph):
            return result
        if isinstance(result, Graph):
            return ShardedGraph(result, {}, None)
        raise TypeError("shard callable must return a ShardedGraph or Graph")
    raise TypeError("shard must be a ShardSpec or graph callable")


__all__ = [
    "ShardSpec",
    "ShardedGraph",
    "apply_sharding",
    "shard_attention",
    "shard_gdn",
    "shard_short_conv",
]
