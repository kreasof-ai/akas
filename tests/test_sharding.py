"""Canonical compiler sharding tests for tensor-parallel blocks."""

import numpy as np

from akas.checkpoints.upload import WeightShard, apply_weight_shard
from akas.compilation.sharding import (
    ShardSpec,
    shard_attention,
    shard_gdn,
    shard_short_conv,
)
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


def test_fp8_short_conv_shards_weights_and_scales():
    from copy import deepcopy

    rows, channels, taps = 1, 256, 3
    graph = Graph(contract="reference", phase="forward")
    x = graph.buffer("x", (rows, channels), "float32", role="input")
    in_weight = graph.buffer(
        "blk.0.in_proj.weight", (3 * channels, channels), "uint8", role="weight"
    )
    in_scales = graph.buffer("blk.0.in_proj.scales", (6, 2), "bfloat16", role="weight")
    projection = graph.buffer("blk.0.projection", (rows, 3 * channels), "float32")
    graph(
        "fp8_linear",
        dict(r=rows, k=channels, o=3 * channels, input_dtype="float32"),
        x,
        in_weight,
        in_scales,
        projection,
    )
    state = graph.buffer(
        "blk.0.conv_state", (1, taps - 1, channels), "float32", role="state"
    )
    mixed = graph.buffer("blk.0.mixed", (rows, channels), "float32")
    active = graph.buffer("active", (rows,), "int32", role="input")
    conv_weight = graph.buffer(
        "blk.0.shortconv.conv.weight", (channels * taps,), "float32", role="weight"
    )
    graph(
        "conv",
        dict(r=1, c=channels, length=taps),
        projection.view((rows * 3 * channels,)),
        conv_weight,
        state,
        mixed.view((rows * channels,)),
        active,
    )
    out_weight = graph.buffer(
        "blk.0.out_proj.weight", (channels, channels), "uint8", role="weight"
    )
    out_scales = graph.buffer(
        "blk.0.out_proj.scales", (2, 2), "bfloat16", role="weight"
    )
    output = graph.buffer("blk.0.operator_output", (rows, channels), "float32")
    graph(
        "fp8_linear",
        dict(r=rows, k=channels, o=channels, input_dtype="float32"),
        mixed,
        out_weight,
        out_scales,
        output,
    )
    tokens = graph.buffer("tokens", (rows,), "int32", role="input")
    lengths = graph.buffer("lengths", (rows,), "int32", role="input")
    graph.bind_requests(
        inputs={"tokens": "tokens", "lengths": "lengths", "x": "x", "active": "active"},
        prediction="blk.0.operator_output",
    )

    pristine = deepcopy(graph)
    sharded = shard_short_conv(graph, Parallelism(0, 2))
    assert sharded.graph.buffers["blk.0.in_proj.weight"].shape == (384, 256)
    assert sharded.graph.buffers["blk.0.in_proj.scales"].shape == (3, 2)
    assert sharded.graph.buffers["blk.0.out_proj.weight"].shape == (256, 128)
    assert sharded.graph.buffers["blk.0.out_proj.scales"].shape == (2, 1)
    assert sharded.weight_shards["blk.0.in_proj.scales"].ranges == (
        (0, 1),
        (2, 3),
        (4, 5),
    )
    assert sharded.weight_shards["blk.0.out_proj.scales"].ranges == ((0, 1),)
    assert sharded.weight_shards["blk.0.out_proj.scales"].axis == 1

    rank1 = shard_short_conv(pristine, Parallelism(1, 2))
    assert rank1.graph.buffers["blk.0.in_proj.scales"].shape == (3, 2)
    assert rank1.weight_shards["blk.0.in_proj.scales"].ranges == (
        (1, 2),
        (3, 4),
        (5, 6),
    )
    assert rank1.weight_shards["blk.0.out_proj.scales"].ranges == ((1, 2),)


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
        axis=0, ranges=((0, 4), (8, 12), (16, 20)), shape=(24, 8)
    )
    assert sharded.weight_shards["blk.0.shortconv.conv.weight"] == WeightShard(
        axis=0, ranges=((0, 4),), shape=(8, 3)
    )
    assert sharded.weight_shards["blk.0.shortconv.out_proj.weight"] == WeightShard(
        axis=1, ranges=((0, 4),), shape=(8, 8)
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


def attention_graph(
    rows=1, heads=4, kv_heads=2, depth=8, width=32, capacity=4, qk_norm=False
):
    graph = Graph(contract="reference", phase="forward")
    x = graph.buffer("x", (rows * width,), "float32", role="input")

    def projection(name, weight_name, k, o):
        weight = graph.buffer(weight_name, (k * o,), "float32", role="weight")
        out = graph.buffer(name, (rows, o), "float32")
        graph(
            "linear",
            dict(
                r=rows,
                k=k,
                o=o,
                matrix_output=True,
                output_stride=o,
                output_offset=0,
            ),
            x,
            weight,
            out,
        )
        return out

    q = projection("q", "wq", width, heads * depth)
    k = projection("k", "wk", width, kv_heads * depth)
    v = projection("v", "wv", width, kv_heads * depth)
    positions = graph.buffer("positions", (rows,), "int32", role="input")
    if qk_norm:
        q_weight = graph.buffer("qnw", (depth,), "float32", role="weight")
        qn = graph.buffer("qn", (rows * heads * depth,), "float32")
        graph(
            "rms",
            dict(r=rows * heads, c=depth, eps=1e-6),
            q.view((rows * heads * depth,)),
            q_weight,
            qn,
        )
        qr = graph.buffer("qr", (rows, heads * depth), "float32")
        graph(
            "rope",
            dict(r=rows, h=heads, d=depth, theta=10000.0),
            qn,
            qr,
            positions,
        )
        k_weight = graph.buffer("knw", (depth,), "float32", role="weight")
        kn = graph.buffer("kn", (rows * kv_heads * depth,), "float32")
        graph(
            "rms",
            dict(r=rows * kv_heads, c=depth, eps=1e-6),
            k.view((rows * kv_heads * depth,)),
            k_weight,
            kn,
        )
        kr = graph.buffer("kr", (rows, kv_heads * depth), "float32")
        graph(
            "rope",
            dict(r=rows, h=kv_heads, d=depth, theta=10000.0),
            kn,
            kr,
            positions,
        )
        q, k = qr, kr
    kc = graph.buffer("kc", (1, kv_heads, capacity, depth), "float32", role="state")
    vc = graph.buffer("vc", (1, kv_heads, capacity, depth), "float32", role="state")
    ks = graph.buffer("ks", (1, kv_heads, capacity, 1), "float32", role="state")
    vs = graph.buffer("vs", (1, kv_heads, capacity, 1), "float32", role="state")
    active = graph.buffer("active", (rows,), "int32", role="input")
    params = dict(
        r=rows,
        h=heads,
        kh=kv_heads,
        d=depth,
        capacity=capacity,
        chunk=1,
        kv_dtype="float32",
        unit_scales=True,
        provider="cuda",
    )
    graph("cache_write", params, k, v, kc, vc, ks, vs, positions, active)
    attended = graph.buffer("attended", (rows * heads * depth,), "float32")
    graph(
        "attention",
        params,
        q,
        kc,
        vc,
        ks,
        vs,
        attended,
        positions,
        active,
    )
    weight = graph.buffer("wo", (heads * depth * width,), "float32", role="weight")
    output = graph.buffer("output", (rows * width,), "float32")
    graph(
        "linear",
        dict(r=rows, k=heads * depth, o=width, output_stride=width, output_offset=0),
        attended,
        weight,
        output,
    )
    tokens = graph.buffer("tokens", (rows,), "int32", role="input")
    lengths = graph.buffer("lengths", (rows,), "int32", role="input")
    graph.bind_requests(
        inputs={
            "tokens": "tokens",
            "lengths": "lengths",
            "x": "x",
            "positions": "positions",
            "active": "active",
        },
        prediction="output",
    )
    return graph


def gdn_graph(rows=1, heads=4, key_heads=None, key_dim=4, value_dim=4, width=8):
    graph = Graph(contract="reference", phase="forward")
    slots = 1
    key_heads = heads if key_heads is None else key_heads
    channels = 2 * key_heads * key_dim + heads * value_dim
    projection = channels + heads * value_dim + 2 * heads
    x = graph.buffer("x", (rows * width,), "float32", role="input")
    in_weight = graph.buffer(
        "blk.0.input.weight", (projection * width,), "float32", role="weight"
    )
    projected = graph.buffer("blk.0.projected", (rows, projection), "float32")
    graph(
        "linear",
        dict(
            r=rows,
            k=width,
            o=projection,
            matrix_output=True,
            output_stride=projection,
            output_offset=0,
        ),
        x,
        in_weight,
        projected,
    )
    conv_weight = graph.buffer(
        "blk.0.conv1d.weight", (channels, 1, 4), "bfloat16", role="weight"
    )
    mapping = graph.buffer("mapping", (slots,), "int32", role="input")
    lengths = graph.buffer("lengths", (slots,), "int32", role="input")
    history = graph.buffer(
        "blk.0.history", (slots, channels, 3), "float32", role="state"
    )
    conv = graph.buffer("blk.0.conv", (rows, channels), "float32")
    graph(
        "gdn_conv",
        dict(
            slots=slots,
            chunk=1,
            pool=slots,
            channels=channels,
            projection=projection,
            dtype="bfloat16",
        ),
        projected,
        conv_weight,
        mapping,
        lengths,
        history,
        conv,
    )
    dt = graph.buffer("blk.0.dt_bias", (heads,), "bfloat16", role="weight")
    decay = graph.buffer("blk.0.A_log", (heads,), "float32", role="weight")
    q = graph.buffer("blk.0.q", (rows, heads, key_dim), "float32")
    k = graph.buffer("blk.0.k", (rows, heads, key_dim), "float32")
    v = graph.buffer("blk.0.v", (rows, heads, key_dim), "float32")
    g = graph.buffer("blk.0.g", (rows, heads), "float32")
    beta = graph.buffer("blk.0.beta", (rows, heads), "float32")
    graph(
        "gdn_prepare",
        dict(
            slots=slots,
            chunk=1,
            pool=slots,
            heads=heads,
            key_heads=key_heads,
            d=key_dim,
            channels=channels,
            projection=projection,
            dtype="bfloat16",
        ),
        conv,
        projected,
        dt,
        decay,
        q,
        k,
        v,
        g,
        beta,
    )
    matrix = graph.buffer(
        "blk.0.matrix", (slots, heads, key_dim, value_dim), "float32", role="state"
    )
    recurrent = graph.buffer("blk.0.recurrent", (rows, heads, key_dim), "float32")
    graph(
        "gdn_scan",
        dict(
            slots=slots,
            chunk=1,
            pool=slots,
            heads=heads,
            d=key_dim,
            tile=32,
            dtype="bfloat16",
        ),
        q,
        k,
        v,
        g,
        beta,
        mapping,
        lengths,
        matrix,
        recurrent,
    )
    norm_weight = graph.buffer(
        "blk.0.norm.weight", (value_dim,), "float32", role="weight"
    )
    normalized = graph.buffer("blk.0.normalized", (rows, heads * value_dim), "bfloat16")
    graph(
        "gdn_norm",
        dict(
            slots=slots,
            chunk=1,
            pool=slots,
            heads=heads,
            d=value_dim,
            channels=channels,
            projection=projection,
            eps=1e-6,
            dtype="bfloat16",
        ),
        recurrent,
        projected,
        norm_weight,
        normalized,
    )
    out_weight = graph.buffer(
        "blk.0.out_proj.weight", (width, heads * value_dim), "bfloat16", role="weight"
    )
    output = graph.buffer("output", (rows, width), "float32")
    graph(
        "bf16_linear",
        dict(r=rows, k=heads * value_dim, o=width),
        normalized,
        out_weight,
        output,
    )
    tokens = graph.buffer("tokens", (rows,), "int32", role="input")
    graph.bind_requests(
        inputs={
            "tokens": "tokens",
            "lengths": "lengths",
            "x": "x",
            "mapping": "mapping",
        },
        prediction="output",
    )
    return graph


def test_attention_shards_heads_weights_and_state():
    graph = attention_graph()
    sharded = shard_attention(graph, Parallelism(0, 2))
    assert sharded.graph.buffers["q"].shape == (1, 16)
    assert sharded.graph.buffers["k"].shape == (1, 8)
    assert sharded.graph.buffers["v"].shape == (1, 8)
    assert sharded.graph.buffers["attended"].shape == (16,)
    assert sharded.graph.buffers["kc"].shape == (1, 1, 4, 8)
    assert sharded.graph.buffers["ks"].shape == (1, 1, 4, 1)
    assert sharded.graph.buffers["wq"].shape == (512,)
    assert sharded.graph.buffers["wk"].shape == (256,)
    assert sharded.graph.buffers["wo"].shape == (512,)
    attention = next(call for call in sharded.graph.calls if call.kind == "attention")
    assert attention.parameters["h"] == 2
    assert attention.parameters["kh"] == 1
    assert sharded.weight_shards["wq"].ranges == ((0, 16),)
    assert sharded.weight_shards["wk"].ranges == ((0, 8),)
    assert sharded.weight_shards["wo"].ranges == ((0, 16),)
    assert any(call.kind == "comm.all_reduce" for call in sharded.graph.calls)


def test_attention_shards_qk_norm_and_rope_chain():
    graph = attention_graph(qk_norm=True)
    sharded = shard_attention(graph, Parallelism(0, 2))
    assert sharded.graph.buffers["qn"].shape == (16,)
    assert sharded.graph.buffers["kn"].shape == (8,)
    assert sharded.graph.buffers["qr"].shape == (1, 16)
    assert sharded.graph.buffers["kr"].shape == (1, 8)
    ropes = [call for call in sharded.graph.calls if call.kind == "rope"]
    assert [call.parameters["h"] for call in ropes] == [2, 1]
    norms = [call for call in sharded.graph.calls if call.kind == "rms"]
    assert [call.parameters["r"] for call in norms] == [2, 1]
    assert sharded.weight_shards["wq"].ranges == ((0, 16),)
    assert sharded.weight_shards["wk"].ranges == ((0, 8),)


def test_gdn_shards_heads_state_and_projection():
    graph = gdn_graph()
    sharded = shard_gdn(graph, Parallelism(0, 2))
    assert sharded.graph.buffers["blk.0.input.weight"].shape == (288,)
    assert sharded.graph.buffers["blk.0.conv1d.weight"].shape == (24, 1, 4)
    assert sharded.graph.buffers["blk.0.projected"].shape == (1, 36)
    assert sharded.graph.buffers["blk.0.conv"].shape == (1, 24)
    assert sharded.graph.buffers["blk.0.q"].shape == (1, 2, 4)
    assert sharded.graph.buffers["blk.0.matrix"].shape == (1, 2, 4, 4)
    assert sharded.graph.buffers["blk.0.normalized"].shape == (1, 8)
    assert sharded.graph.buffers["output"].shape == (1, 8)
    prepare = next(call for call in sharded.graph.calls if call.kind == "gdn_prepare")
    assert prepare.parameters["heads"] == 2
    assert prepare.parameters["key_heads"] == 2
    assert prepare.parameters["channels"] == 24
    assert prepare.parameters["projection"] == 36
    assert sharded.weight_shards["blk.0.dt_bias"].ranges == ((0, 2),)
    assert sharded.weight_shards["blk.0.A_log"].ranges == ((0, 2),)
    assert any(call.kind == "comm.all_reduce" for call in sharded.graph.calls)


def test_gdn_shards_grouped_key_heads():
    graph = gdn_graph(heads=4, key_heads=2)
    sharded = shard_gdn(graph, Parallelism(0, 2))
    prepare = next(call for call in sharded.graph.calls if call.kind == "gdn_prepare")
    assert prepare.parameters["heads"] == 2
    assert prepare.parameters["key_heads"] == 1
    assert prepare.parameters["channels"] == 16
    assert prepare.parameters["projection"] == 28
    assert sharded.graph.buffers["blk.0.q"].shape == (1, 2, 4)
    assert sharded.weight_shards["blk.0.input.weight"].ranges == (
        (0, 4),
        (8, 12),
        (16, 24),
        (32, 40),
        (48, 50),
        (52, 54),
    )


def test_weight_shard_applies_to_numpy_source():
    values = np.arange(24).reshape(6, 4)
    shard = WeightShard(axis=0, ranges=((0, 2), (4, 6)))
    np.testing.assert_array_equal(
        apply_weight_shard(values, shard), values[[0, 1, 4, 5]]
    )
    columns = WeightShard(axis=1, ranges=((1, 3),))
    np.testing.assert_array_equal(columns.apply(values), values[:, 1:3])

    flat = WeightShard(axis=0, ranges=((0, 2), (4, 6)), shape=(6, 4))
    np.testing.assert_array_equal(flat.apply(values.reshape(-1)), values[[0, 1, 4, 5]])
