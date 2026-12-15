"""Automatic weight/graph sharding for canonical tensor-parallel blocks.

The first supported rewrite is LFM2-style channel-parallel short convolution.
It shards the input projection, depthwise convolution state, and output
projection, then inserts the required all-reduce. Unsupported layouts fail
closed rather than producing a silently incorrect program.
"""

from dataclasses import dataclass

from akas.checkpoints.upload import WeightShard
from akas.graph import Graph
from akas.parallel import Parallelism, ParallelPlan
from tensor.runtime.communication import Movement, buffer_nbytes


_PROJECTION_KINDS = frozenset(
    {"split_linear", "linear", "bf16_linear", "fp8_linear", "quantized_projection"}
)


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
        if not blocks or any(block != "short_conv" for block in blocks):
            raise ValueError("only short_conv sharding is currently supported")
        object.__setattr__(self, "blocks", blocks)

    def apply(self, graph):
        if not isinstance(graph, Graph):
            raise TypeError("sharding needs an AKAS Graph")
        return shard_short_conv(graph, self.parallelism)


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
    if call.kind not in _PROJECTION_KINDS:
        return None
    x = call.bindings.get("x") if call.bindings else None
    w = call.bindings.get("w") if call.bindings else None
    out = call.bindings.get("out") if call.bindings else None
    if x is None and len(call.arguments) >= 3:
        x, w, out = call.arguments[0], call.arguments[1], call.arguments[-1]
    if x is None or w is None or out is None:
        return None
    return x, w, out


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


def _set_first_dimension(graph, name, old, new):
    spec = graph.buffers[name]
    if not spec.shape or spec.shape[0] != old:
        raise ValueError(f"unexpected sharded buffer shape: {name}")
    graph.replace_buffer(name, shape=(new, *spec.shape[1:]))


def _projection_producer(graph, calls, target):
    matches = []
    for index, call in enumerate(calls):
        parts = _projection_parts(call)
        if parts is not None and _base(graph, parts[2]) == target:
            matches.append((index, call, parts))
    if len(matches) != 1:
        raise ValueError(f"expected one projection producer for {target}")
    return matches[0]


def _projection_consumer(graph, calls, target):
    matches = []
    for index, call in enumerate(calls):
        parts = _projection_parts(call)
        if parts is not None and _base(graph, parts[0]) == target:
            matches.append((index, call, parts))
    if len(matches) != 1:
        raise ValueError(f"expected one projection consumer for {target}")
    return matches[0]


def shard_short_conv(graph, parallelism):
    """Shard LFM2-style short-convolution blocks along channels.

    The input projection is split into its three channel gates, the depthwise
    convolution and state are sharded by channel, and the output projection is
    split along its input columns. The output projection produces a partial
    hidden state, so one all-reduce is inserted immediately after it.
    """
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
            if producer_parts[1] not in graph.buffers:
                raise ValueError("short convolution input projection has no weight")
            if consumer_parts[1] not in graph.buffers:
                raise ValueError("short convolution output projection has no weight")
            if producer.parameters.get("parts", 1) != 1:
                raise NotImplementedError("split short-conv input projections")
            if consumer.parameters.get("parts", 1) != 1:
                raise NotImplementedError("split short-conv output projections")
            if any(
                call_.kind in ("fp8_linear", "quantized_projection")
                or any(
                    key in call_.parameters for key in ("ggml", "weight_parts", "type")
                )
                for call_ in (producer, consumer)
            ):
                raise NotImplementedError("quantized short-conv sharding")
            if producer.parameters.get("o") != 3 * channels:
                raise ValueError("unexpected short-conv input projection geometry")
            if (
                consumer.parameters.get("k") != channels
                or consumer.parameters.get("o") != channels
            ):
                raise ValueError("unexpected short-conv output projection geometry")

            in_weight = producer_parts[1]
            out_weight = consumer_parts[1]
            in_spec = graph.buffers[in_weight]
            out_spec = graph.buffers[out_weight]
            conv_spec = graph.buffers[conv_weight]
            if not (
                in_spec.shape == (3 * channels, channels)
                or in_spec.shape == (3 * channels * channels,)
            ):
                raise ValueError("unexpected short-conv input projection weight")
            if not (
                out_spec.shape == (channels, channels)
                or out_spec.shape == (channels * channels,)
            ):
                raise ValueError("unexpected short-conv output projection weight")
            if conv_spec.shape[0] != channels and conv_spec.shape != (
                channels * parameters.get("length", 1),
            ):
                raise ValueError("unexpected short-conv convolution weight")

            _set_last_dimension(graph, _base(graph, x), 3 * channels, 3 * local)
            _set_last_dimension(graph, _base(graph, out), channels, local)
            _set_last_dimension(graph, _base(graph, state), channels, local)
            journal = call.bindings.get("journal")
            if journal is not None:
                _set_last_dimension(graph, _base(graph, journal), channels, local)
            if len(in_spec.shape) == 1:
                graph.replace_buffer(in_weight, shape=(3 * local * channels,))
            else:
                _set_first_dimension(graph, in_weight, 3 * channels, 3 * local)
            if len(conv_spec.shape) == 1:
                length = parameters.get("length", 1)
                graph.replace_buffer(conv_weight, shape=(local * length,))
            else:
                _set_first_dimension(graph, conv_weight, channels, local)
            if len(out_spec.shape) == 1:
                graph.replace_buffer(out_weight, shape=(channels * local,))
            else:
                graph.replace_buffer(out_weight, shape=(channels, local))
            weight_shards[in_weight] = WeightShard(
                axis=0,
                ranges=(
                    (begin, end),
                    (channels + begin, channels + end),
                    (2 * channels + begin, 2 * channels + end),
                ),
            )
            weight_shards[conv_weight] = WeightShard(axis=0, ranges=((begin, end),))
            weight_shards[out_weight] = WeightShard(axis=1, ranges=((begin, end),))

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

    plan = ParallelPlan(graph, parallelism)
    for after, movement, output_name in sorted(
        insertions, key=lambda item: item[0], reverse=True
    ):
        plan = plan.with_movement(after, movement, output_name)
    return ShardedGraph(plan.graph, weight_shards, parallelism)


def _replace_parameters(call, updates):
    from dataclasses import replace

    return replace(call, parameters={**call.parameters, **updates})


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
    "shard_short_conv",
]
