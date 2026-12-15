"""Canonical compiler sharding tests for tensor-parallel blocks."""

import numpy as np

from akas.checkpoints.upload import WeightShard, apply_weight_shard
from akas.compilation.sharding import ShardSpec, shard_short_conv
from akas.graph import Graph
from akas.ops.linear.definition import project
from akas.parallel import Parallelism


def short_conv_graph(rows=2, channels=8, taps=3):
    graph = Graph(contract="reference", phase="forward")
    x = graph.buffer("x", (rows, channels), "float32", role="input")
    in_weight = graph.buffer(
        "blk.0.shortconv.in_proj.weight",
        (3 * channels, channels),
        "float32",
        role="weight",
    )
    projection = project(graph, x, in_weight, width=channels, name="blk.0.projection")
    state = graph.buffer(
        "blk.0.conv_state", (1, taps - 1, channels), "float32", role="state"
    )
    mixed = graph.buffer("blk.0.mixed", (rows, channels), "float32")
    active = graph.buffer("active", (rows,), "int32", role="input")
    conv_weight = graph.buffer(
        "blk.0.shortconv.conv.weight",
        (channels, taps),
        "float32",
        role="weight",
    )
    graph(
        "conv",
        dict(r=1, c=channels, length=taps),
        projection,
        conv_weight,
        state,
        mixed,
        active,
    )
    out_weight = graph.buffer(
        "blk.0.shortconv.out_proj.weight",
        (channels, channels),
        "float32",
        role="weight",
    )
    project(graph, mixed, out_weight, width=channels, name="blk.0.operator_output")
    graph.bind_requests(
        inputs={"x": "x", "active": "active"},
        prediction="blk.0.operator_output",
    )
    return graph


def test_compiler_shard_hook_returns_graph_weights_and_parallelism():
    from akas.compilation.compile import _apply_external_shard

    graph, shards, parallelism = _apply_external_shard(
        short_conv_graph(), ShardSpec(Parallelism(0, 2)), None
    )
    assert parallelism == Parallelism(0, 2)
    assert shards["blk.0.shortconv.in_proj.weight"].ranges == (
        (0, 4),
        (8, 12),
        (16, 20),
    )
    assert any(call.kind == "comm.all_reduce" for call in graph.calls)


def test_compile_program_records_weight_shards(monkeypatch, tmp_path):
    import json
    from dataclasses import dataclass

    from akas.compilation import compile as compile_module
    from akas.models.definition import Composition

    @dataclass(frozen=True)
    class Config:
        vocab: int = 8

    class Checkpoint:
        config = Config()

        def program_upload_options(self, weights, *, model_options):
            return {}

    def definition(checkpoint, **kwargs):
        return Composition(flat_short_conv_graph(rows=1))

    def fake_build(bundle, out, **kwargs):
        manifest = dict(bundle.manifest)
        manifest["kernels"] = {}
        path = tmp_path / bundle.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest))
        return manifest

    monkeypatch.setattr(compile_module, "build", fake_build)
    monkeypatch.setattr(
        "akas.artifacts.read.read_program", lambda *args, **kwargs: None
    )

    manifest = compile_module.compile_program(
        Checkpoint(),
        tmp_path,
        definition=definition,
        geometries=[(1, 1)],
        max_requests=1,
        max_context=1,
        provider="cuda",
        target="sm_90",
        search=False,
        shard=ShardSpec(Parallelism(0, 2)),
    )

    shards = manifest["upload_options"]["weight_shards"]
    assert shards["blk.0.shortconv.in_proj.weight"]["ranges"] == [
        [0, 4],
        [8, 12],
        [16, 20],
    ]
    assert shards["blk.0.shortconv.conv.weight"]["ranges"] == [[0, 4]]
    assert shards["blk.0.shortconv.out_proj.weight"]["ranges"] == [[0, 4]]
    assert manifest["parallelism"] == {
        "rank": 0,
        "world_size": 2,
        "group": (0, 1),
    }
    forward = json.loads((tmp_path / manifest["phases"][0]["path"]).read_text())[
        "forward"
    ]
    assert any(call["kind"] == "comm.all_reduce" for call in forward["calls"])


def test_short_conv_shards_weights_state_and_communication():
    graph = short_conv_graph()
    sharded = shard_short_conv(graph, Parallelism(0, 2))

    assert sharded.graph.buffers["blk.0.shortconv.in_proj.weight"].shape == (12, 8)
    assert sharded.graph.buffers["blk.0.shortconv.conv.weight"].shape == (4, 3)
    assert sharded.graph.buffers["blk.0.shortconv.out_proj.weight"].shape == (8, 4)
    assert sharded.graph.buffers["blk.0.projection"].shape == (2, 12)
    assert sharded.graph.buffers["blk.0.mixed"].shape == (2, 4)
    assert sharded.graph.buffers["blk.0.conv_state"].shape == (1, 2, 4)
    assert sharded.graph.buffers["blk.0.operator_output"].shape == (2, 8)

    communication = [
        call for call in sharded.graph.calls if call.kind.startswith("comm.")
    ]
    assert len(communication) == 1
    assert communication[0].kind == "comm.all_reduce"
    assert communication[0].arguments == ("blk.0.operator_output",)
    assert communication[0].parameters["movement"]["bytes"] == 2 * 8 * 4

    assert sharded.weight_shards["blk.0.shortconv.in_proj.weight"] == WeightShard(
        axis=0, ranges=((0, 4), (8, 12), (16, 20))
    )
    assert sharded.weight_shards["blk.0.shortconv.conv.weight"] == WeightShard(
        axis=0, ranges=((0, 4),)
    )
    assert sharded.weight_shards["blk.0.shortconv.out_proj.weight"] == WeightShard(
        axis=1, ranges=((0, 4),)
    )


def test_short_conv_shard_spec_matches_direct_rewrite():
    graph = short_conv_graph()
    spec = ShardSpec(Parallelism(1, 2))
    sharded = spec.apply(graph)
    assert sharded.parallelism == Parallelism(1, 2)
    assert sharded.weight_shards["blk.0.shortconv.in_proj.weight"].ranges == (
        (4, 8),
        (12, 16),
        (20, 24),
    )


def flat_short_conv_graph(rows=2, channels=8, taps=3):
    graph = Graph(contract="reference", phase="forward")
    x = graph.buffer("x", (rows * channels,), "float32", role="input")
    in_weight = graph.buffer(
        "blk.0.shortconv.in_proj.weight",
        (3 * channels * channels,),
        "float32",
        role="weight",
    )
    projection = graph.buffer("blk.0.projection", (rows * 3 * channels,), "float32")
    graph(
        "linear",
        dict(
            r=rows,
            k=channels,
            o=3 * channels,
            output_stride=3 * channels,
            output_offset=0,
            optimized=True,
            weight_dtype="float32",
        ),
        x,
        in_weight,
        projection,
    )
    state = graph.buffer(
        "blk.0.conv_state", (1, taps - 1, channels), "float32", role="state"
    )
    mixed = graph.buffer("blk.0.mixed", (rows * channels,), "float32")
    active = graph.buffer("active", (rows,), "int32", role="input")
    conv_weight = graph.buffer(
        "blk.0.shortconv.conv.weight", (channels * taps,), "float32", role="weight"
    )
    graph(
        "conv",
        dict(r=1, c=channels, length=taps),
        projection,
        conv_weight,
        state,
        mixed,
        active,
    )
    out_weight = graph.buffer(
        "blk.0.shortconv.out_proj.weight",
        (channels * channels,),
        "float32",
        role="weight",
    )
    output = graph.buffer("blk.0.operator_output", (rows * channels,), "float32")
    graph(
        "linear",
        dict(
            r=rows,
            k=channels,
            o=channels,
            output_stride=channels,
            output_offset=0,
            optimized=True,
            weight_dtype="float32",
        ),
        mixed,
        out_weight,
        output,
    )
    tokens = graph.buffer("tokens", (rows,), "int32", role="input")
    lengths = graph.buffer("lengths", (rows,), "int32", role="input")
    graph.bind_requests(
        inputs={
            "tokens": "tokens",
            "lengths": "lengths",
            "x": "x",
            "active": "active",
        },
        prediction="blk.0.operator_output",
    )
    return graph


def test_short_conv_supports_flat_reference_weights():
    graph = flat_short_conv_graph()
    sharded = shard_short_conv(graph, Parallelism(1, 2))
    assert sharded.graph.buffers["blk.0.shortconv.in_proj.weight"].shape == (96,)
    assert sharded.graph.buffers["blk.0.shortconv.conv.weight"].shape == (12,)
    assert sharded.graph.buffers["blk.0.shortconv.out_proj.weight"].shape == (32,)
    assert sharded.graph.buffers["blk.0.projection"].shape == (24,)
    assert sharded.graph.buffers["blk.0.mixed"].shape == (8,)
    assert sharded.graph.buffers["blk.0.operator_output"].shape == (16,)
    producer = next(call for call in sharded.graph.calls if call.kind == "linear")
    assert producer.parameters["o"] == 12
    assert producer.parameters["output_stride"] == 12
    assert sharded.weight_shards["blk.0.shortconv.in_proj.weight"].ranges == (
        (4, 8),
        (12, 16),
        (20, 24),
    )


def test_weight_shard_applies_to_numpy_source():
    values = np.arange(24).reshape(6, 4)
    shard = WeightShard(axis=0, ranges=((0, 2), (4, 6)))
    np.testing.assert_array_equal(
        apply_weight_shard(values, shard), values[[0, 1, 4, 5]]
    )
    columns = WeightShard(axis=1, ranges=((1, 3),))
    np.testing.assert_array_equal(columns.apply(values), values[:, 1:3])
