"""Opt-in HIP scheduling and replay checks for immutable AKAS programs."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from akas.execution.forward import Forward


def test_search_at_first_decode_positions():
    from akas.benchmarking.workload import load
    from akas.compilation.regions import _phase_search
    from akas.compilation.tuning import SearchSettings

    positions = load("single-user-long-context-v1")["prefix_tokens"]
    options = dict(cover_implementations=True, cache_working_set_bytes=4096)
    settings = SearchSettings(decode_positions=positions, **options)
    phase = dict(short="small", long="large", threshold=65536)
    program = dict(
        decode_phases=phase,
        phases=[dict(phase=k, rows=1, chunk=1) for k in ("small", "large")],
    )
    policy = dict(pipeline_tiles=True)
    searches = _phase_search(settings, program, policy)
    assert searches["small"].decode_positions == tuple(
        n for n in positions if n < 65536
    )
    assert searches["large"].decode_positions == tuple(
        n for n in positions if n >= 65536
    )
    assert settings.decode_positions == tuple(positions)
    assert not _phase_search(SearchSettings(), program, {})
    with pytest.raises(ValueError, match="phased attention"):
        _phase_search(settings, program, {})
    with pytest.raises(ValueError, match="coverage"):
        _phase_search(SearchSettings(decode_positions=[1], **options), program, policy)
    with pytest.raises(ValueError, match="conditioned"):
        SearchSettings(decode_positions=[1])
    for invalid in ((False,), (-1,), (2, 1), (1, 1), (1.5,), tuple(range(33))):
        with pytest.raises(ValueError, match="positions"):
            SearchSettings(decode_positions=invalid, **options)


def test_position_cases_share_only_matching_inputs():
    import numpy as np

    from akas.compilation.tuning import _decode_case
    from akas.ops.planning import validation

    params = dict(
        r=1,
        h=4,
        kh=1,
        d=8,
        capacity=16,
        kv_dtype="float16",
        splits=4,
        unit_scales=True,
        provider="webgpu",
    )
    signature = [
        dict(name=name, shape=shape, dtype=dtype)
        for name, shape, dtype in [
            ("q", (1, 32), "float32"),
            ("kc", (1, 1, 16, 8), "float16"),
            ("vc", (1, 1, 16, 8), "float16"),
            ("ks", (1, 1, 16, 1), "float32"),
            ("vs", (1, 1, 16, 1), "float32"),
            ("out", (160,), "float32"),
            ("positions", (1,), "int32"),
            ("enabled", (1,), "int32"),
        ]
    ]

    def sample(n):
        return validation(
            "pipelined_attention_partial", dict(params, _decode_position=n), signature
        )

    base = sample(0)
    cached = {}
    early = _decode_case(base, 0, cached, lambda: base)
    late = _decode_case(base, 15, cached, lambda: sample(15))
    assert late is _decode_case(base, 15, cached, pytest.fail)
    assert early.arguments["positions"].item() == 0
    assert late.arguments["positions"].item() == 15
    for name in ("kc", "vc"):
        assert early.arguments[name] is late.arguments[name] is late.expected[name]
    parts = early.expected["out"].reshape(4, 4, 10)
    assert np.all(parts[:, 0, -1] == 1) and np.all(parts[:, 1:, -1] == 0)
    assert np.isneginf(parts[:, 1:, -2]).all()
    assert np.all(late.expected["out"].reshape(4, 4, 10)[:, :, -1] > 0)
    different = sample(9)
    different.arguments["kc"].flat[0] += 1
    with pytest.raises(ValueError, match="changed"):
        _decode_case(base, 9, cached, lambda: different)
    with pytest.raises(ValueError, match="fixture"):
        _decode_case(base, 8, cached, lambda: different)
    for invalid in (-1, 16, True):
        with pytest.raises(ValueError, match="position"):
            sample(invalid)


def test_complete_position_search_measures_regressions_and_rejects_them(tmp_path):
    from akas.compilation.tuning import Measurement, Workload, tune
    from akas.kernels.spec import Implementation

    variant = Implementation(
        "add",
        "baseline",
        "packed",
        space=(("threads", (64, 128, 256)),),
        factory="kernel",
    )
    costs = {None: (1, 10), 64: (1.1, 1), 128: (0.5, 9), 256: (0.8, 8)}
    seen = []

    def measure(item, parameters, workload):
        threads = parameters.get("threads")
        seen.append((threads, workload.inputs))
        return Measurement(costs[threads][workload.inputs], True)

    result = tune(
        "add",
        dict(c=256),
        [Workload(f"pos{i}", inputs=i) for i in range(2)],
        measure,
        budget=3,
        contract="packed",
        target="sm_89",
        catalog=[variant],
        cover_implementations=True,
        complete_workloads=True,
    )
    assert set(seen) == {(t, i) for t in costs for i in range(2)}
    assert result.schedule == {"threads": 256}
    assert result.measurements == (0.8, 8) and result.score == 0.8
    checkpoint = tmp_path / "progress.json"
    checkpoint.write_text("incomplete trace")
    for _ in range(2):
        seen.clear()
        result = tune(
            "add",
            dict(c=256),
            [Workload(f"pos{i}", inputs=i) for i in range(2)],
            measure,
            budget=3,
            contract="packed",
            target="sm_89",
            catalog=[variant],
            baseline={"threads": 64, "implementation": variant.identifier},
            checkpoint=checkpoint,
            cover_implementations=True,
            complete_workloads=True,
        )
        assert len(seen) == 6
        assert set(seen) == {(t, i) for t in (64, 128, 256) for i in range(2)}
        assert result.schedule == {"threads": 64}
    assert checkpoint.read_text() == "incomplete trace"


def test_prior_decode_search_requires_identical_region_and_hardware(tmp_path):
    from akas.artifacts.write import copy
    from akas.benchmarking.provenance import digest
    from akas.compilation.regions import _decode_pipelines, _reuse_pipeline
    from akas.graph import Graph

    with pytest.raises(ValueError, match="both decode"):
        _decode_pipelines(dict(decode_phases=dict(short="a", long="b")), {"a": None})
    program = dict(decode_phases=dict(short="a", long="b"))
    assert _decode_pipelines(program, {"a": "packed_ffn", "b": "wave_decode"}) == {
        "a": ("packed_ffn", None, None),
        "b": ("wave_decode", None, None),
    }
    with pytest.raises(ValueError, match="invalid decode pipeline policy"):
        _decode_pipelines(program, {"a": "packed_ffn", "b": "unknown"})
    graph = Graph(contract="reference", phase="decode")
    graph.buffer("x", (1,), "float32")
    graph("ffn", {}, "x")
    key = graph.calls[0].key
    device = SimpleNamespace(info=dict(name="GPU", arch="gfx1031"))
    context = dict(
        graph=graph.metadata(),
        target="gfx1031",
        provider="hip",
        device=dict(name="GPU"),
        bitwise_references={key: "frozen"},
        settings=dict(cover_implementations=True, cache_working_set_bytes=4096),
    )
    tuning = dict(
        region_search="searched",
        verified_rewrite_inputs={"x": "v"},
        region_context=context,
        coverage=dict(complete=True),
        operations=[
            dict(
                key=key,
                search_identity="searched",
                eligible_implementations=["test"],
                coverage=[dict(identifier="test", status="passed")],
            )
        ],
    )
    source, out = tmp_path / "donor", tmp_path / "out"
    source.mkdir()
    binary = source / "kernel.tbin"
    binary.write_bytes(b"test")
    records = {key: dict(path=binary.name, sha256=digest(binary))}
    donor = dict(tuning=tuning, kernels=records)

    def reuse():
        return _reuse_pipeline(
            (source, donor),
            out,
            graph,
            {key: dict(sha256="frozen")},
            {"x": "v"},
            device,
        )

    for field, value in (
        ("device", dict(name="other")),
        ("bitwise_references", {key: "wrong"}),
        ("target", "other"),
        ("graph", dict(graph.metadata(), calls=[])),
    ):
        old = context[field]
        context[field] = value
        with pytest.raises(ValueError, match="incompatible"):
            reuse()
        context[field] = old
        assert not out.exists()
    tuning["operations"] *= 2
    with pytest.raises(ValueError, match="incompatible"):
        reuse()
    tuning["operations"].pop()
    with pytest.raises(ValueError, match="collision"):
        copy(source, out, kernels=dict(records, duplicate=records[key]))
    assert not out.exists()
    assert reuse()["kernels"] == records
    with pytest.raises(ValueError, match="collision"):
        copy(source, out, kernels=records)
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        copy(source, out, kernels=records)
    assert (out / binary.name).read_bytes() == b"test"


def test_position_publication_needs_matching_evidence(monkeypatch):
    from dataclasses import asdict

    from akas.compilation.regions import _verify_image
    from akas.compilation.tuning import SearchSettings

    monkeypatch.setattr(
        "tensor.artifacts.format.read_artifact",
        lambda path: ({"files": {"kernel.hsaco": "image"}}, {}),
    )
    call = SimpleNamespace(key="attn", parameters={})
    settings = SearchSettings(
        cache_working_set_bytes=4096,
        cover_implementations=True,
        decode_positions=(0, 8),
        samples=3,
    )
    candidates = [
        dict(
            status="passed",
            identifier="op",
            parameters={},
            decode_position=position,
            bitwise_reference_sha256="original",
            bitwise_outputs={
                "out": dict(
                    bitwise=True,
                    reference_sha256=str(position),
                    candidate_sha256=str(position),
                )
            },
            image_sha256="image",
            timing=dict(
                metric="completed_seconds",
                median_seconds=seconds,
                completed_seconds=[seconds] * 3,
                warmup=1,
                repeats=3,
                samples=3,
            ),
        )
        for position, seconds in ((0, 1.0), (8, 2.0))
    ]
    selected = dict(
        implementation="op", schedule={}, measurements=[1.0, 2.0], score=1.0
    )
    operation = dict(key="attn", selected=selected, candidates=candidates)
    tuning = dict(operations=[operation], context=dict(settings=asdict(settings)))
    assert _verify_image(None, tuning, call, "original") is candidates[0]
    for schedule in (
        {"implementation": "other"},
        {"implementation": "op", "stages": 2},
    ):
        with pytest.raises(ValueError, match="published schedule"):
            _verify_image(None, tuning, call, "original", schedule=schedule)
    controls = [
        dict(c, parameters={"mode": "control"}, image_sha256="control")
        for c in candidates
    ]
    operation["candidates"] = controls + candidates
    assert _verify_image(None, tuning, call, "original") is candidates[0]
    for invalid in (candidates[:1], candidates[::-1], candidates * 2):
        operation["candidates"] = controls + invalid
        with pytest.raises(ValueError, match="decode positions"):
            _verify_image(None, tuning, call, "original")
    event = dict(
        metric="gpu_seconds",
        protocol="hip-stream-events-v1",
        median_seconds=1.0,
        median_gpu_seconds=1.0,
        gpu_seconds=[1.0] * 3,
        intervals_seconds=[[1.0] * 3] * 3,
        warmup=1,
        repeats=3,
        samples=3,
    )
    for changes in (
        dict(decode_position=False),
        dict(decode_position=8),
        dict(image_sha256="stale"),
        dict(timing=dict(candidates[0]["timing"], repeats=1)),
        dict(timing=event),
        dict(bitwise_outputs=candidates[1]["bitwise_outputs"]),
        dict(
            bitwise_outputs={
                "out": dict(
                    candidates[0]["bitwise_outputs"]["out"], candidate_sha256="stale"
                )
            }
        ),
        dict(bitwise_outputs={"out": {"bitwise": False}}),
        dict(bitwise_reference_sha256="other"),
    ):
        operation["candidates"] = controls + [
            dict(candidates[0], **changes),
            candidates[1],
        ]
        with pytest.raises(ValueError, match="decode positions"):
            _verify_image(None, tuning, call, "original")


def test_window_pipeline_checks_query_and_result(monkeypatch):
    from akas.compilation.regions import _verify_image

    monkeypatch.setattr(
        "tensor.artifacts.format.read_artifact",
        lambda path: ({"files": {"kernel.hsaco": "published"}}, {}),
    )
    call = SimpleNamespace(key="window", parameters={})
    evidence = {
        n: dict(bitwise=True, reference_sha256=n, candidate_sha256=n)
        for n in ("q", "out")
    }
    candidate = dict(
        status="passed",
        identifier="op",
        parameters={},
        bitwise_reference_sha256="original",
        bitwise_outputs=evidence,
        image_sha256="published",
    )
    operation = dict(
        key=call.key,
        selected=dict(implementation="op", schedule={}),
        candidates=[candidate],
    )

    def verify():
        return _verify_image(
            None, dict(operations=[operation]), call, "original", outputs=("q", "out")
        )

    assert verify() is candidate
    for invalid in (
        {"q": evidence["q"]},
        {"out": evidence["out"]},
        dict(evidence, extra=evidence["out"]),
        dict(evidence, q=dict(evidence["q"], candidate_sha256="changed")),
        dict(evidence, out=dict(evidence["out"], bitwise=False)),
    ):
        candidate["bitwise_outputs"] = invalid
        with pytest.raises(ValueError, match="bitwise qualification"):
            verify()


def test_scheduler_candidates_preserve_ordered_incumbent(monkeypatch):
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops import planning

    monkeypatch.setattr(planning, "planning_rules", tuple)
    graph = Graph(contract="reference")
    choices = candidates(graph, provider="hip", target="gfx1031")
    assert choices == [{}, {"dispatch": {"queues": 2}}, {"dispatch": {"queues": 3}}]
    for policy in choices:
        assert lower(graph, policy=policy, provider="hip") == (graph, None)
    with pytest.raises(ValueError, match="HIP program"):
        lower(graph, policy=choices[1], provider="cuda")


@pytest.mark.parametrize("queues", [0, -1, True, 1.5, 9])
def test_invalid_dispatch_policy(tmp_path, queues):
    from akas.compilation.compile import compile_program

    with pytest.raises(ValueError, match="queues"):
        compile_program(
            None,
            tmp_path,
            definition=None,
            provider="hip",
            max_requests=1,
            max_context=1,
            policy={"dispatch": {"queues": queues}},
        )


def test_hip_overlap_cache_identity(monkeypatch, tmp_path):
    from akas.compilation.emit import needs_build
    from akas.compilation.source import export_kernel
    from tensor.compiler.hip.identity import lowering_hash

    def source(specialize):
        return export_kernel(
            "akas.compilation.regions",
            "staged_expressions_kernel",
            [],
            [],
            1,
            specialize,
        )

    original = source(False)
    changed = source(True)
    assert changed != original
    src = tmp_path / "staged.py"
    binary = src.with_suffix(".tbin")
    src.write_bytes(original.encode())
    binary.touch()
    assert needs_build(src, binary, changed, "gfx1031", provider="hip")
    baseline = lowering_hash()
    read = Path.read_bytes
    for name in (
        "prologue.py",
        "staging.py",
        "horizontal.py",
        "partition.py",
        "analysis.py",
        "chain.py",
        "wave_tile.py",
        "stagger.py",
        "retain.py",
        "regroup.py",
        "packed.py",
        "working_set.py",
        "tables.py",
        "pdl.py",
    ):

        def changed_module(path, name=name):
            return read(path) + (b"\\n# test change" if path.name == name else b"")

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_bytes", changed_module)
            assert lowering_hash() != baseline
            assert source(False) != original
    assert source(False) == original and lowering_hash() == baseline


def test_unknown_and_stateful_operations_are_fenced():
    from akas.graph import Graph

    graph = Graph(contract="reference")
    x = graph.buffer("x", (4,), "float32")
    y = graph.buffer("y", (4,), "float32")
    z = graph.buffer("z", (4,), "float32", role="state")
    graph("rms", {"r": 1, "c": 4}, x, x, y)
    graph("rms", {"r": 1, "c": 4}, z, x, y)
    graph("unknown", {}, x, y)
    forward = SimpleNamespace(definition=graph, buffers={"y": y})
    assert Forward._dispatch_options(forward, {}) == {}
    options = Forward._dispatch_options(
        forward, {"provider": "hip", "dispatch": {"version": 1, "queues": 2}}
    )
    assert options == {"queues": 2, "writes": [(y,), None, None]}


@pytest.mark.parametrize("queues", [2, 3])
def test_scratch_lifetimes_follow_queues_and_views(queues):
    from akas.compilation.buffers import scratch_slots
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph

    graph = Graph(contract="reference")
    x = graph.buffer("x", (4,), "float32", role="input")
    w = graph.buffer("w", (4,), "float32", role="weight")
    a, b, c = (graph.buffer(n, (4,), "float32") for n in "abc")
    view = graph.view("view", a, (1, 4))
    y = graph.buffer("y", (4,), "float32", role="output")
    z = graph.buffer("z", (4,), "float32", role="output")
    p = {"r": 1, "c": 4}
    graph("rms", p, x, w, a)
    graph("rms", p, view, w, y)
    graph("rms", p, x, w, b)
    graph("rms", p, b, w, z)
    graph("rms", p, y, z, c)
    assert scratch_slots(graph) == [["a", "b", "c"]]
    assert scratch_slots(graph, queues=queues) == [["a", "c"], ["b"]]
    policy = {"dispatch": {"queues": queues, "concurrent_scratch": True}}
    assert policy in candidates(graph, provider="hip", target="gfx1031")
    assert lower(graph, policy=policy, provider="hip") == (graph, None)
    graph.bind_requests(inputs={"input": "x"}, prediction="c", features={"y": "y"})
    assert scratch_slots(graph, queues=queues) == [["a"], ["b"], ["c"]]


@pytest.mark.parametrize("role", ["state", "journal"])
def test_concurrent_scratch_reuse_across_fence(role):
    from akas.compilation.buffers import scratch_slots
    from akas.graph import Graph

    graph = Graph(contract="reference")
    x = graph.buffer("x", (4,), "float32", role="input")
    s = graph.buffer("s", (4,), "float32", role=role)
    a, b = (graph.buffer(n, (4,), "float32") for n in "ab")
    p = {"r": 1, "c": 4}
    graph("rms", p, x, x, a)
    graph("rms", p, x, x, s)
    graph("rms", p, x, x, b)
    assert scratch_slots(graph, queues=2) == [["a", "b"]]
    for invalid in (False, 0, -1, 2.0):
        with pytest.raises(ValueError, match="queue count"):
            scratch_slots(graph, queues=invalid)


@pytest.mark.parametrize("queues,value", [(1, True), (2, 1), (2, "true")])
def test_invalid_concurrent_scratch(queues, value):
    from akas.compilation.policy import dispatch_queues

    with pytest.raises(ValueError, match="concurrent_scratch"):
        dispatch_queues({"queues": queues, "concurrent_scratch": value}, "hip")


def test_region_search_retains_only_live_winners():
    from akas.compilation.regions import _compose_search
    from akas.graph import Graph

    graph = Graph(contract="reference")
    retained = graph("rms", {"r": 1})
    new = graph("parallel_linear", {"k": 256})

    def trace(call):
        return dict(
            key=call.key,
            kind=call.kind,
            parameters=call.parameters,
            eligible_implementations=["impl"],
            coverage=[dict(identifier="impl", status="passed")],
            selected=dict(implementation="impl", schedule={}, measurements=[1.0]),
        )

    kernels = {
        c.key: dict(
            kind=c.kind, parameters=c.parameters, schedule={"implementation": "impl"}
        )
        for c in graph.calls
    }
    old = dict(
        identity="original",
        profile={"entries": []},
        operations=[trace(retained), dict(trace(retained), key="removed")],
    )
    extra = dict(identity="new", context={}, operations=[trace(new)])
    result = _compose_search(graph, kernels, old, extra, "phase")
    assert [op["search_identity"] for op in result["operations"]] == ["original", "new"]
    assert [e["operation"] for e in result["profile"]["entries"]] == [
        "rms",
        "parallel_linear",
    ]
    result["verified_rewrite_inputs"] = {"prior": "source"}
    successor = dict(extra, identity="next", operations=[trace(new)])
    repeated = _compose_search(
        graph,
        kernels,
        dict(result, operations=result["operations"][:1]),
        successor,
        "next-phase",
    )
    assert [op["search_identity"] for op in repeated["operations"]] == [
        "original",
        "next",
    ]
    assert repeated["prior_regions"][0]["verified_rewrite_inputs"] == {
        "prior": "source"
    }
    with pytest.raises(ValueError, match="unknown region search"):
        _compose_search(
            graph,
            kernels,
            old,
            dict(extra, operations=[dict(trace(new), search_identity="wrong")]),
            "phase",
        )
    with pytest.raises(ValueError, match="inventory"):
        _compose_search(graph, kernels, old, dict(extra, operations=[]), "phase")
    with pytest.raises(ValueError, match="incomplete region search"):
        _compose_search(graph, kernels, dict(old, excluded=["unknown"]), extra, "phase")
    kernels[retained.key]["schedule"]["implementation"] = "changed"
    with pytest.raises(ValueError, match="differs"):
        _compose_search(graph, kernels, old, extra, "phase")


def test_region_rewrite_matches_the_binary_even_with_stale_labels(monkeypatch):
    pytest.importorskip("tilelang")
    from tensor.compiler.frontend import portable
    from akas.compilation import regions
    from akas.graph import Graph
    from akas.kernels.definition import define

    graph = Graph(contract="reference", phase="decode")
    params = dict(r=1, k=256, o=32, ggml=True, type=2, optimized=True)
    key = graph("linear", params).key
    spec = dict(kind="linear", parameters=params, phase="decode", contract="reference")
    caps = dict(provider="hip", target="gfx1031")
    physical = {"implementation": "linear.hip.shfl_gemv"}
    recorded = {
        "implementation": "linear.webgpu.packed:vector-decode",
        "decode_layout": 0,
    }
    kernel = define(spec, physical, caps)
    monkeypatch.setattr(regions, "artifact_path", lambda root, row: root)
    monkeypatch.setattr(portable, "export_spec", lambda path: {"kernel": kernel})
    candidate = dict(
        identifier=physical["implementation"], parameters=params, status="passed"
    )
    data = dict(
        **caps,
        kernels={key: dict(**spec, schedule=recorded, sha256="digest")},
        tuning=dict(
            profile=dict(schema="tensor.schedule-profile.v1", **caps, entries=[]),
            operations=[dict(key=key, candidates=[candidate])],
        ),
    )
    profile, checks = regions._physical_profile(data, None, graph, include_norm=False)
    assert profile.select("linear", params, **caps) == physical
    assert checks[key]["recorded"] == recorded
    candidate["status"] = "rejected"
    with pytest.raises(ValueError, match="no schedule reproduces"):
        regions._physical_profile(data, None, graph, include_norm=False)


def test_horizontal_projection_contract():
    from akas.compilation.policy import lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference")
    x = graph.buffer("x", (256,), "float32")
    outputs = []
    for i, width in enumerate((32, 16, 16)):
        w = graph.buffer(f"w{i}", (width * 36,), "uint32", role="weight")
        out = graph.buffer(f"out{i}", (width,), "float32")
        outputs.append(out)
        graph("linear", dict(r=1, k=256, o=width, ggml=True, type=2), x, w, out)
    policy = {"linear": {"parallel_projections": True}}
    fused, _ = lower(
        Graph.from_metadata(graph.metadata()), policy=policy, provider="hip"
    )
    (call,) = fused.calls
    assert call.kind == "parallel_linear"
    assert graph_outputs(call, contract=graph.contract) == ("out0", "out1", "out2")

    def select(kind, parameters, **kwargs):
        if parameters["o"] == 32:
            return {"implementation": "linear.hip.shfl_gemv"}
        return {"implementation": "linear.webgpu.packed:archived-decode"}

    historical, _ = lower(
        Graph.from_metadata(graph.metadata()),
        policy=policy,
        provider="hip",
        schedules=SimpleNamespace(select=select),
    )
    (mixed,) = historical.calls
    assert mixed.parameters["algorithms"] == ["shuffle", "archived", "archived"]
    from dataclasses import replace

    graph.calls.pop()
    view = graph.view("alias", outputs[0], (32,))
    graph.buffer("another", (32 * 36,), "uint32", role="weight")
    graph.calls[1] = replace(graph.calls[0], arguments=("x", "another", view.name))
    lower(graph, policy=policy, provider="hip")
    assert len(graph.calls) == 2
    with pytest.raises(ValueError, match="HIP"):
        lower(graph, policy=policy, provider="webgpu")


def test_tiled_projections_require_the_same_activation_and_tile():
    from akas.compilation.policy import lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference")
    packed = graph.buffer("packed", (4096,), "uint32")
    scales = graph.buffer("scales", (512,), "float32")
    sums = graph.buffer("sums", (512,), "int32")
    for i, width in enumerate((128, 64, 64)):
        weight = graph.buffer(f"w{i}", (36 * width,), "uint32", role="weight")
        out = graph.buffer(f"y{i}", (32 * width,), "float32")
        graph(
            "linear",
            dict(
                r=32,
                k=256,
                o=width,
                ggml=True,
                type=2,
                q16=True,
                integer={"fixed_residual": False},
            ),
            packed,
            scales,
            sums,
            weight,
            out,
        )

    def select(kind, parameters, **kwargs):
        return dict(
            implementation="linear.webgpu.two_component",
            integer_layout=int(parameters["o"] == 128),
            integer_k=32,
        )

    def grouped(selector=select):
        return lower(
            Graph.from_metadata(graph.metadata()),
            policy={"linear": {"parallel_projections": True}},
            provider="hip",
            target="gfx1031",
            schedules=SimpleNamespace(select=selector),
        )[0]

    a, b = grouped().calls
    assert (a.kind, b.kind) == ("linear", "parallel_q16")
    assert b.arguments == ("packed", "scales", "sums", "w1", "y1", "w2", "y2")
    assert graph_outputs(b, contract="reference") == ("y1", "y2")
    packed = lambda *a, **kw: {"implementation": "linear.webgpu.packed"}
    (fused,) = grouped(packed).calls
    assert fused.parameters["widths"] == [128, 64, 64]
    assert fused.parameters["integer_layout"] == 0
    assert (
        grouped(lambda *a, **kw: {**packed(), "unknown": 1}).metadata()
        == graph.metadata()
    )
    graph.replace_buffer("sums", shape=(511,))
    assert grouped().metadata() == graph.metadata()


def test_frozen_bitwise_gate_uses_named_inputs_and_exact_bits():
    from contextlib import nullcontext
    import numpy as np
    from akas.compilation.tuning import _check_bitwise
    from akas.validation import ValidationCase

    signature = [{"name": n, "dtype": "float32"} for n in ("x", "out")]
    x = np.array([1.25, -0.0], dtype="float32")
    case = ValidationCase(dict(x=x, out=np.zeros_like(x)), dict(x=x, out=x.copy()))
    released = []

    def upload(array):
        value = array.copy()
        return SimpleNamespace(
            to_numpy=value.copy, value=value, release=lambda: released.append(True)
        )

    original = SimpleNamespace(
        manifest=dict(arguments=signature[::-1]),
        launch=lambda out, source: np.copyto(out.value, source.value),
    )
    device = SimpleNamespace(load=lambda _: nullcontext(original), from_numpy=upload)
    actual = x.copy()
    buffers = {"out": SimpleNamespace(to_numpy=actual.copy)}
    evidence = {}
    _check_bitwise(device, "parent", signature, case, buffers, evidence)
    assert evidence["bitwise_outputs"]["out"]["bitwise"]
    actual[1] = 0.0
    with pytest.raises(ValueError, match="bitwise output mismatch"):
        _check_bitwise(device, "parent", signature, case, buffers, evidence)
    assert not evidence["bitwise_outputs"]["out"]["bitwise"]
    assert len(released) == 4
    with pytest.raises(ValueError, match="ABI mismatch"):
        _check_bitwise(device, "parent", signature[:1], case, buffers, evidence)


def test_parallel_reference_compares_each_original_output():
    from contextlib import nullcontext
    import numpy as np
    from akas.compilation.tuning import _check_bitwise, ParallelReference
    from akas.validation import ValidationCase

    def upload(array):
        value = array.copy()
        return SimpleNamespace(to_numpy=value.copy, value=value, release=lambda: None)

    def load(index):
        kernel = SimpleNamespace(
            manifest=dict(
                arguments=[dict(name=n, dtype="float32") for n in ("x", "out")]
            ),
            launch=lambda x, out: np.copyto(out.value, x.value + index),
        )
        return nullcontext(kernel)

    device = SimpleNamespace(load=load, from_numpy=upload)
    signature = [dict(name=f"arg{i}", dtype="float32") for i in range(6)]
    values = {
        a["name"]: np.array([i], dtype="float32") for i, a in enumerate(signature)
    }
    outputs = {f"arg{2 * i + 1}": values[f"arg{2 * i}"] + i for i in range(3)}
    case = ValidationCase(values, dict(values, **outputs))
    buffers = {n: upload(v) for n, v in outputs.items()}
    evidence = {}

    def check(refs=(0, 1, 2)):
        _check_bitwise(
            device, ParallelReference(refs), signature, case, buffers, evidence
        )

    check()
    assert evidence["bitwise_outputs"].keys() == outputs.keys()
    with pytest.raises(ValueError, match="mismatch for arg3"):
        check((0, 2, 1))
    with pytest.raises(ValueError, match="ABI mismatch"):
        check((0, 1))
    signature[-1]["dtype"] = "int32"
    with pytest.raises(ValueError, match="ABI mismatch"):
        check()


def test_frozen_staged_gate_checks_original_and_host_bits():
    from contextlib import nullcontext
    import numpy as np
    from akas.compilation.tuning import _check_bitwise
    from akas.validation import ValidationCase

    def upload(array):
        value = array.copy()
        return SimpleNamespace(to_numpy=value.copy, value=value, release=lambda: None)

    original = SimpleNamespace(
        manifest=dict(arguments=[dict(name=n, dtype="float32") for n in ("x", "out")]),
        launch=lambda source, out: np.copyto(out.value, source.value),
    )
    device = SimpleNamespace(load=lambda _: nullcontext(original), from_numpy=upload)
    signature = [dict(name=n, dtype="float32") for n in ("arg0", "arg1")]
    signature.append(dict(name="words", dtype="uint32"))
    x = np.array([-0.0, 1.25], dtype="float32")
    words = np.array([0xFFFFFFFF], dtype="uint32")
    case = ValidationCase(
        dict(arg0=x, arg1=np.zeros_like(x), words=np.zeros_like(words)),
        dict(arg0=x, arg1=x.copy(), words=words),
    )
    buffers = dict(arg1=upload(x), words=upload(words))
    evidence = {}

    def check(names=("arg0", "arg1")):
        _check_bitwise(
            device, "parent", signature, case, buffers, evidence, staged=names
        )

    check()
    assert evidence["bitwise_outputs"]["arg1"]["source"] == "original"
    assert evidence["bitwise_outputs"]["words"]["source"] == "host"
    with pytest.raises(ValueError, match="ABI mismatch"):
        check(("arg1", "arg0"))
    buffers["words"].value[0] = 0
    with pytest.raises(ValueError, match="mismatch for words"):
        check()
    buffers["arg1"].value[0] = 0.0
    with pytest.raises(ValueError, match="mismatch for arg1"):
        check()
    signature[-1]["dtype"] = "float32"
    with pytest.raises(ValueError, match="ABI mismatch"):
        check()


def test_frozen_tile_compares_both_sources_before_timing():
    from contextlib import nullcontext
    import numpy as np
    from akas.compilation.tuning import _check_bitwise
    from akas.validation import ValidationCase

    released, timings = [], []

    def upload(a):
        value = a.copy()
        return SimpleNamespace(
            value=value, to_numpy=value.copy, release=lambda: released.append(True)
        )

    def arg(name):
        return dict(name=name, shape=[2], dtype="float32")

    kernels = {
        "first": SimpleNamespace(
            manifest=dict(arguments=list(map(arg, ["x", "w", "out"]))),
            launch=lambda x, w, tmp: np.copyto(tmp.value, x.value * w.value),
        ),
        "last": SimpleNamespace(
            manifest=dict(arguments=list(map(arg, ["x", "out", "positions"]))),
            launch=lambda tmp, out, pos: np.copyto(
                out.value, tmp.value[::-1] + pos.value
            ),
        ),
    }
    device = SimpleNamespace(
        load=lambda key: nullcontext(kernels[key]),
        from_numpy=upload,
        empty=lambda shape, dtype: upload(np.empty(shape, dtype)),
    )
    args = {f"arg{i}": np.array([i, i + 1], dtype="float32") for i in range(4)}
    output = np.array([5, 4], dtype="float32")
    case = ValidationCase(args, dict(args, arg2=output))
    evidence = {}
    signature = list(map(arg, args))
    buffers = {"arg2": upload(output)}

    def measure(ordered, groups, extra):
        assert not released
        assert ordered == list(kernels.values())
        assert groups == [
            ["arg0", "arg1", "intermediate"],
            ["intermediate", "arg2", "arg3"],
        ]
        np.testing.assert_array_equal(extra["intermediate"].value, [0, 2])
        timings.append(True)

    def check():
        _check_bitwise(
            device,
            ("first", "last"),
            signature,
            case,
            buffers,
            evidence,
            measure_ordered=measure,
        )

    check()
    assert evidence["bitwise_outputs"]["arg2"]["bitwise"]
    buffers["arg2"].value[0] += 1
    with pytest.raises(ValueError, match="mismatch for arg2"):
        check()
    signature[3]["shape"] = [3]
    with pytest.raises(ValueError, match="ABI mismatch"):
        check()
    assert timings == [True] and len(released) == 10


def test_frozen_pair_compares_after_unary_conversion():
    from contextlib import nullcontext
    import numpy as np
    from akas.compilation.tuning import _check_bitwise
    from akas.validation import ValidationCase

    released = []

    def upload(array):
        value = array.copy()
        return SimpleNamespace(
            to_numpy=value.copy, value=value, release=lambda: released.append(True)
        )

    x = np.array([1.25, -0.0], "float32")
    y = (x * 2).astype("float16")
    case = ValidationCase(dict(x=x, out=np.zeros_like(y)), dict(x=x, out=y))
    source = dict(name="x", shape=[2], dtype="float32")
    output = dict(name="out", shape=[2], dtype="float16")
    intermediate = dict(source, name="out")
    kernels = {
        "first": SimpleNamespace(
            manifest=dict(arguments=[intermediate, source]),
            launch=lambda tmp, a: np.copyto(tmp.value, 2 * a.value),
        ),
        "last": SimpleNamespace(
            manifest=dict(arguments=[output, source]),
            launch=lambda out, tmp: np.copyto(out.value, tmp.value),
        ),
    }
    device = SimpleNamespace(
        load=lambda key: nullcontext(kernels[key]),
        from_numpy=upload,
        empty=lambda shape, dtype: upload(np.empty(shape, dtype)),
    )
    buffers = {"out": upload(y)}
    args = (device, ("first", "last"), [source, output], case, buffers, {})
    _check_bitwise(*args)
    buffers["out"].value[1] = 0.0
    with pytest.raises(ValueError, match="bitwise output mismatch"):
        _check_bitwise(*args)
    assert len(released) == 6
    intermediate["shape"] = [3]
    with pytest.raises(ValueError, match="epilogue ABI mismatch"):
        _check_bitwise(*args)


@pytest.mark.parametrize("kind", ["linear", "ffn"])
@pytest.mark.parametrize("rows", [8, 32, 128])
def test_half_prefetch_preserves_layout_and_abi(kind, rows):
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference", phase="prefill")
    packed = rows < 128
    params = dict(
        r=rows,
        k=32,
        o=128,
        type=2 if packed else 1,
        ggml=True,
        half_accum=True,
        input_dtype="float16",
    )
    weights = ["w", "w2"] if kind == "ffn" else ["w"]
    graph(
        kind,
        params,
        graph.buffer("x", (rows * 32,), "float16"),
        *(
            graph.buffer(n, (576,), "uint32", role="weight")
            if packed
            else graph.buffer(n, (4096,), "float16")
            for n in weights
        ),
        graph.buffer("out", (rows * 128,), "float32"),
    )
    caps = dict(provider="hip", target="gfx1031")
    policy = {"linear": {"q4_half" if packed else "prefetch_half": True}}
    assert policy in candidates(graph, **caps)
    assert policy not in candidates(graph, provider="webgpu", target=None)

    def rewrite(**options):
        schedule = (
            dict(implementation="linear.webgpu.short_half", half_layout=2) | options
        )
        selected = SimpleNamespace(select=lambda *a, **kw: schedule)
        return lower(
            Graph.from_metadata(graph.metadata()),
            schedules=selected,
            policy=policy,
            **caps,
        )[0].calls[0]

    result = rewrite()
    assert (
        result.kind == ("q4_half_" if packed else "prefetch_") + kind
        and result.parameters["half_layout"] == 2
    )
    assert result.arguments == graph.calls[0].arguments
    assert graph_outputs(result, contract="reference") == ("out",)
    for opts in (
        dict(half_pad=0),
        dict(half_k=32),
        dict(half_native=False),
        dict(half_layout=5),
        dict(implementation="other"),
    ):
        assert rewrite(**opts) == graph.calls[0]
    if packed:
        assert policy not in candidates(graph, provider="hip", target="gfx1100")
        assert {"linear": {"prefetch_half": True}} not in candidates(graph, **caps)
        graph.replace_buffer("w", role="scratch")
        assert rewrite() == graph.calls[0]
        graph.replace_buffer("w", role="weight", shape=(575,))
    else:
        graph.replace_buffer("w", alias_of="x")
    assert rewrite() == graph.calls[0]


@pytest.mark.parametrize("kind,rows,layout", [("linear", 32, 3), ("ffn", 8, 0)])
def test_q4_half_reconstructs_frozen_tile(kind, rows, layout):
    pytest.importorskip("tilelang")
    import tvm
    from akas.kernels.definition import define

    caps = dict(provider="hip", target="gfx1031")
    params = dict(
        r=rows, k=64, o=128, ggml=True, type=2, input_dtype="float16", half_accum=True
    )
    old = dict(kind=kind, parameters=params, contract="reference", phase="prefill")
    new = dict(old, kind="q4_half_" + kind, parameters=dict(params, half_layout=layout))
    for schedule in ({}, dict(half_k=32, half_pad=0, packed_fma=True)):
        source = define(
            old,
            dict(
                implementation="linear.webgpu.short_half",
                half_layout=layout,
                half_k=schedule.get("half_k", 16),
                half_pad=schedule.get("half_pad", 1),
                half_native=True,
            ),
            caps,
        )
        if schedule.get("packed_fma"):
            source = source.with_attr("tensor.hip.half_fma", "packed")
        assert tvm.ir.structural_equal(source, define(new, schedule, caps))
    for bad in (dict(half_k=64), dict(half_pad=True), dict(packed_fma=1)):
        with pytest.raises(ValueError):
            define(new, bad, caps)


@pytest.mark.parametrize("kind", ["linear", "linear_add"])
@pytest.mark.parametrize("option", ["wave_decode", "pipeline_decode", "packed_decode"])
def test_wave_decode_preserves_projection_bindings(kind, option):
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference", phase="decode")
    args = [
        graph.buffer("x", (2048,), "float32"),
        graph.buffer("w", (589824,), "uint32", role="weight"),
    ]
    if kind == "linear_add":
        args.append(graph.buffer("residual", (2048,), "float32"))
    graph(
        kind,
        dict(r=1, k=2048, o=2048, ggml=True, type=2),
        *args,
        graph.buffer("out", (2048,), "float32"),
    )
    caps = dict(provider="hip", target="gfx1031")
    policy = {"linear": {option: True}}
    assert policy in candidates(graph, **caps)
    assert policy not in candidates(graph, provider="hip", target="gfx1100")
    name = "linear.hip.shfl_gemv" + ("_add" if kind == "linear_add" else "")

    def rewrite(implementation=name, **settings):
        profile = SimpleNamespace(
            select=lambda *a, **kw: dict(implementation=implementation, **settings)
        )
        return lower(
            Graph.from_metadata(graph.metadata()),
            schedules=profile,
            policy=policy,
            **caps,
        )[0].calls[0]

    wave = rewrite()
    assert wave.kind == option.removesuffix("decode") + kind
    assert wave.arguments == graph.calls[0].arguments
    assert graph_outputs(wave, contract="reference") == ("out",)
    assert rewrite("other") == rewrite(sg=False) == graph.calls[0]
    graph.phase = "prefill"
    assert rewrite() == graph.calls[0]
    graph.phase = "decode"
    graph.replace_buffer("out", alias_of="residual" if kind == "linear_add" else "x")
    assert rewrite() == graph.calls[0]


def test_packed_vector_requires_original_layout_and_exact_shape():
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference", phase="decode")
    graph(
        "linear",
        dict(r=1, k=2048, o=128000, ggml=True, type=14),
        graph.buffer("x", (2048,), "float32"),
        graph.buffer("w", (53760000,), "uint32", role="weight"),
        graph.buffer("out", (128000,), "float32"),
    )
    caps = dict(provider="hip", target="gfx1031")
    policy = {"linear": {"packed_decode": True}}
    assert policy in candidates(graph, **caps)

    def rewrite(layout):
        profile = SimpleNamespace(
            select=lambda *a, **kw: dict(
                implementation="linear.webgpu.packed:vector-decode",
                decode_layout=layout,
            )
        )
        return lower(
            Graph.from_metadata(graph.metadata()),
            schedules=profile,
            policy=policy,
            **caps,
        )[0].calls[0]

    replacement = rewrite(0)
    assert (
        replacement.kind == "packed_vector"
        and replacement.arguments == graph.calls[0].arguments
    )
    assert graph_outputs(replacement, contract="reference") == ("out",)
    assert rewrite(1) == graph.calls[0]
    graph.replace_buffer("w", shape=(53759999,))
    assert rewrite(0) == graph.calls[0]


def test_wave_tree_rms_requires_distinct_flat_buffers_and_known_tree():
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference", phase="decode")
    graph(
        "rms",
        dict(r=1, c=2048, eps=1e-5),
        graph.buffer("x", (2048,), "float32"),
        graph.buffer("w", (2048,), "float32", role="weight"),
        graph.buffer("out", (2048,), "float32"),
    )
    caps = dict(provider="hip", target="gfx1031")
    policy = {"normalization": {"wave_tree": True}}
    assert policy in candidates(graph, **caps)
    assert policy not in candidates(graph, provider="hip", target="gfx1100")

    def rewrite(implementation="normalization.kernel", **settings):
        profile = SimpleNamespace(
            select=lambda *a, **kw: dict(implementation=implementation, **settings)
        )
        return lower(
            Graph.from_metadata(graph.metadata()),
            schedules=profile,
            policy=policy,
            **caps,
        )[0].calls[0]

    parallel = "normalization.webgpu.parallel-subgroup"
    tree = rewrite()
    assert (
        tree.kind == "tree_rms" and tree.parameters["norm_algorithm"] == "serial-tree"
    )
    assert tree.arguments == graph.calls[0].arguments
    assert graph_outputs(tree, contract="reference") == ("out",)
    assert rewrite(parallel, sg=False).parameters["norm_algorithm"] == "parallel-tree"
    assert rewrite(parallel, sg=True) == rewrite("unknown") == graph.calls[0]
    graph.replace_buffer("out", alias_of="x")
    assert rewrite() == graph.calls[0]


@pytest.mark.parametrize("blocks", [1, 2, 4, 8])
@pytest.mark.parametrize("compact", [False, True])
def test_overlap_chains_preserve_ownership_and_bindings(blocks, compact):
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference", phase="decode")

    def vector(n):
        return graph.buffer(n, (2048,), "float32")

    def weight(n):
        return graph.buffer(n, (589824,), "uint32", role="weight")

    residual = vector("residual")
    x = vector("x")
    y = vector("y")
    graph(
        "rms",
        dict(r=1, c=2048, eps=1e-5),
        residual,
        graph.buffer("scale", (2048,), "float32", role="weight"),
        x,
    )
    params = dict(r=1, k=2048, o=2048, type=2, ggml=True)
    graph("ffn", params, x, weight("gate"), weight("up"), y)
    graph("linear_add", params, y, weight("down"), residual, vector("out"))
    caps = dict(provider="hip", target="gfx1031")
    policy = {"linear": {"overlap_blocks": blocks}}
    if compact:
        policy["linear"]["compact_scales"] = True
    assert policy in candidates(graph, **caps)
    assert policy not in candidates(graph, provider="hip", target="gfx1100")

    def rewrite(**changes):
        schedules = dict(
            rms={"implementation": "normalization.kernel"},
            ffn={"implementation": "linear.webgpu.packed:archived-decode"},
            linear_add={"implementation": "linear.hip.shfl_gemv_add"},
        )
        schedules.update(changes)
        profile = SimpleNamespace(select=lambda kind, *a, **kw: schedules[kind])
        return lower(
            Graph.from_metadata(graph.metadata()),
            policy=policy,
            schedules=profile,
            **caps,
        )[0]

    result = rewrite()
    a, b, c = result.calls
    assert [a.kind, b.kind, c.kind] == [
        "overlap_rms",
        "overlap_ffn",
        "overlap_linear_add",
    ]
    assert a.arguments[-2:] == b.arguments[4:6]
    assert b.arguments[-1] == c.arguments[-1]
    assert graph_outputs(a, contract="reference") == ("x", *a.arguments[-2:])
    assert graph_outputs(b, contract="reference") == ("y", c.arguments[-1])
    assert graph_outputs(c, contract="reference") == ("out",)
    assert "contractions" not in b.parameters
    tree = rewrite(
        ffn=dict(
            implementation="linear.webgpu.packed:quantized-decode",
            sg=False,
            gemv_threads=128,
            gemv_lanes=16,
            gemv_unroll=1,
            gemv_chains=1,
        )
    ).calls[1]
    assert tree.parameters["contractions"] == [[True] * 8, [True] + [False] * 7]
    if blocks == 8:
        pytest.importorskip("tilelang")
        from akas.kernels.definition import define

        spec = dict(
            kind=tree.kind,
            parameters=tree.parameters,
            contract="reference",
            phase="decode",
        )
        specialized = define(spec, {"specialize": True}, caps).script()
        assert specialized.count("tensor_round_f32") == 14
        assert specialized.count("__fmaf_rn") == 18
        assert "tensor_round_f32" not in define(spec, {}, caps).script()
    for n in (*a.arguments[-2:], b.arguments[-1]):
        assert result.buffers[n].role == "scratch"
        assert result.buffers[n].shape == (
            blocks * ((512 if compact else 2048) if n == b.arguments[-1] else 1024),
        )
    assert rewrite(ffn={"implementation": "unknown"}).calls == graph.calls
    assert rewrite(linear_add={"implementation": "unknown"}).calls == graph.calls
    assert rewrite(rms={"implementation": "unknown"}).calls == graph.calls
    from akas.compilation.staged import _apply

    group = tuple(x.key for x in graph.calls)
    keys = [x.key for x in result.calls]
    for keep in (True, False):
        candidate = rewrite()
        data = dict(
            forward=graph.metadata(), overlap_sources=dict.fromkeys(keys, group)
        )
        additions = dict(
            kernels=dict.fromkeys(keys, {}),
            tuning=dict(operations=[dict(key=k) for k in keys]),
        )
        _apply(
            data,
            candidate,
            additions,
            lambda *_: dict(decision="staged" if keep else "ordered graph retained"),
        )
        assert candidate.metadata() == (result if keep else graph).metadata()
        decision = data["staged_partitions"][a.key]
        assert decision["positions"] == [0]
        assert ("rejected_search" in decision) != keep
    if blocks == 8:
        _check_staged_depths(graph, rewrite, policy)
    graph.replace_buffer("down", alias_of="gate")
    assert rewrite().calls == graph.calls
    for invalid in (True, 0, 3, 16):
        with pytest.raises(ValueError, match="staged blocks"):
            lower(graph, policy={"linear": {"overlap_blocks": invalid}}, **caps)


def _check_staged_depths(graph, rewrite, policy):
    from akas.compilation.staged import _apply, _choose, _select

    def sample(n):
        return dict(
            warmup=1,
            samples=3,
            repeats=1,
            metric="completed_seconds",
            completed_seconds=[n] * 3,
            median_seconds=n,
        )

    def compare(old, new):
        depth = new[0].parameters["stage_blocks"]
        a, b, c = {1: (10, 8, 9), 2: (10, 8, 8), 4: (10, 8, 8), 8: (20, 7, 11)}[depth]
        if fallback:
            b = a
        timings = [
            dict(ordered=sample(a), staged=sample(b)),
            dict(staged=sample(c), ordered=sample(a)),
        ]
        resources = dict(
            occupancy_matches_query=True,
            active_blocks_per_multiprocessor=4,
            occupancy_bound=dict(active_blocks_per_multiprocessor=4),
            hsaco=dict(vgpr_spill_count=0, sgpr_spill_count=0),
        )
        return dict(
            decision=_select(timings, [resources]),
            timings=timings,
            inputs={},
            outputs={},
            working_set={},
        )

    for fallback in (False, True):
        variants = []
        for depth in (1, 2, 4, 8):
            policy["linear"]["overlap_blocks"] = depth
            variants.append(rewrite())
        first = variants[0]
        for v in variants[1:]:
            first.attach_buffers(
                b for n, b in v.buffers.items() if n not in graph.buffers
            )
        source = tuple(c.key for c in graph.calls)
        keys = {c.key for v in variants for c in v.calls}
        data = dict(
            forward=graph.metadata(), overlap_sources=dict.fromkeys(keys, source)
        )
        additions = dict(
            kernels=dict.fromkeys(keys, {}),
            tuning=dict(operations=[dict(key=k) for k in keys]),
        )
        _apply(data, first, additions, compare, alternatives=variants[1:])
        (row,) = data["staged_partitions"].values()
        assert len(row["alternatives"]) == 3
        assert first.metadata() == (graph if fallback else variants[1]).metadata()
        assert len(data["overlap_sources"]) == (0 if fallback else 3)
        rejected = [r for r in [row, *row["alternatives"]] if "rejected_search" in r]
        assert sum(len(r["rejected_search"]) for r in rejected) == (
            12 if fallback else 9
        )
        if not fallback:
            assert (row["blocks"], row["worst_ratio"]) == (2, 0.8)
            assert row["alternatives"][-1]["decision"] == "faster ordered control"
        for field in (
            "sources",
            "positions",
            "pattern",
            "inputs",
            "outputs",
            "working_set",
        ):
            with pytest.raises(ValueError, match="inconsistent staged depth"):
                _choose([row, dict(row, **{field: None})])


@pytest.mark.parametrize(
    "paired,subgroup", [(False, True), (True, False), (True, True)]
)
def test_packed_expression_host_layout(paired, subgroup):
    import numpy as np
    from akas.ops.linear.validation import q4_expressions

    width = 128 if paired else 256
    lanes = 16 if paired and not subgroup else 32
    depth = 512
    data = np.random.default_rng(211).integers(
        0, 256, 2 * (width // lanes) * (depth // 32) * 18, dtype="uint8"
    )
    expected = []
    for block in range(2):
        for step in range(depth // (lanes * 8)):
            for tx in range(width):
                row = block * (width // lanes) + tx // lanes
                address = (
                    row * (depth // 32) + step * (lanes // 4) + tx % lanes // 4
                ) * 18
                if paired:
                    address += 2 + (tx % 4) * 4
                expected.append(
                    int.from_bytes(
                        data[address : address + (4 if paired else 2)], "little"
                    )
                )
    actual = q4_expressions(
        data.view("uint32"), 2, depth, paired=paired, subgroup=subgroup
    )
    np.testing.assert_array_equal(actual, expected)

    compact = q4_expressions(
        data.view("uint32"),
        2,
        depth,
        paired=paired,
        subgroup=subgroup,
        compact_scales=True,
    )
    np.testing.assert_array_equal(compact, expected if paired else expected[::4])


def test_decode_pipeline_preserves_bound_reduction():
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference", phase="decode")
    graph(
        "ffn",
        dict(r=1, k=2048, o=2048, ggml=True, type=2),
        graph.buffer("x", (2048,), "float32"),
        graph.buffer("gate", (589824,), "uint32", role="weight"),
        graph.buffer("up", (589824,), "uint32", role="weight"),
        graph.buffer("out", (2048,), "float32"),
    )
    caps = dict(provider="hip", target="gfx1031")
    policy = {"linear": {"pipeline_ffn": True}}
    assert policy in candidates(graph, **caps)

    def rewrite(schedule):
        selected = SimpleNamespace(select=lambda *a, **kw: schedule)
        return lower(
            Graph.from_metadata(graph.metadata()),
            schedules=selected,
            policy=policy,
            **caps,
        )[0].calls[0]

    tree = dict(
        implementation="linear.webgpu.packed:quantized-decode",
        sg=False,
        gemv_threads=128,
        gemv_lanes=16,
        gemv_unroll=1,
        gemv_chains=1,
    )
    for schedule, sg in (
        (tree, False),
        ({"implementation": "linear.webgpu.packed:archived-decode"}, True),
    ):
        result = rewrite(schedule)
        assert result.kind == "pipeline_ffn" and result.parameters["subgroup"] is sg
        assert result.arguments == graph.calls[0].arguments
        assert graph_outputs(result, contract="reference") == ("out",)
    assert rewrite({**tree, "gemv_chains": 4}) == graph.calls[0]
    policy = {"linear": {"wave_decode": True}}
    assert rewrite(tree).kind == "pipeline_ffn"
    assert (
        rewrite({"implementation": "linear.webgpu.packed:archived-decode"}).kind
        == "wave_ffn"
    )
    assert rewrite({**tree, "gemv_chains": 4}) == graph.calls[0]
    policy = {"linear": {"pipeline_decode": True}}
    assert rewrite(tree).kind == "tree_ffn"
    assert rewrite({**tree, "gemv_chains": 4}) == graph.calls[0]
    policy = {"linear": {"packed_ffn": True}}
    assert policy in candidates(graph, **caps)
    assert rewrite(tree) == graph.calls[0]
    result = rewrite({"implementation": "linear.webgpu.packed:archived-decode"})
    assert result.kind == "packed_ffn" and result.parameters["subgroup"] is True
    assert result.arguments == graph.calls[0].arguments
    assert graph_outputs(result, contract="reference") == ("out",)
    assert rewrite({}) == graph.calls[0]
    policy = {"linear": {"pipeline_ffn": True}}
    graph.phase = "prefill"
    assert rewrite(tree) == graph.calls[0]
    graph.phase = "decode"
    graph.replace_buffer("out", alias_of="x")
    assert rewrite(tree) == graph.calls[0]


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_tree_search_covers_all_row_traversals(phase):
    from akas.kernels.definition import definition
    from akas.compilation.tuning import Measurement, Workload, tune

    p = dict(
        r=1 if phase == "decode" else 32, c=2048, eps=1e-5, norm_algorithm="serial-tree"
    )
    caps = dict(provider="hip", target="gfx1031")
    spec = dict(kind="tree_rms", parameters=p, contract="reference", phase=phase)
    variant, _ = definition(spec, capabilities=caps)
    choices = []

    def measure(item, parameters, workload):
        option = (parameters.get("tree"), parameters.get("row_reads"))
        choices.append(option)
        if option == ("shuffle", "prefetch"):
            return Measurement(0.0, False)
        return Measurement(0.8 if option == ("permute", "retain") else 1.0, True)

    result = tune(
        "tree_rms",
        p,
        [Workload(phase)],
        measure,
        contract="reference",
        phase=phase,
        catalog=[variant],
        **caps,
        budget=12,
        width=2,
        cover_implementations=True,
        complete_workloads=True,
    )
    assert choices[0] == (None, None) and len(choices) == 10
    assert set(choices[1:]) == {
        (tree, reads)
        for tree in ("shared", "shuffle", "permute")
        for reads in ("original", "retain", "prefetch")
    }
    assert result.schedule == dict(tree="permute", row_reads="retain")


@pytest.mark.parametrize(
    "kind", ["packed_ffn", "packed_linear", "packed_linear_add", "packed_vector"]
)
def test_packed_search_covers_load_and_field_choices(kind):
    from akas.kernels.registry import candidates
    from akas.compilation.tuning import Measurement, Workload, tune

    vector = kind == "packed_vector"
    p = dict(r=1, k=2048, o=10752, ggml=True, type=14 if vector else 2, optimized=True)
    if kind == "packed_ffn":
        p["subgroup"] = True
    caps = dict(provider="hip", target="gfx1031", contract="reference", phase="decode")
    catalog = candidates(kind, p, **caps)
    assert len(catalog) == 2
    assert len(candidates(kind, dict(p, o=2056), **caps)) == 1
    choices = set()

    def measure(item, parameters, workload):
        assert item in catalog and workload.name == "decode"
        mode = parameters.get(
            "packed_mode", "native" if kind == "packed_ffn" else "portable"
        )
        shuffle = parameters.get("permute", False)
        threads = parameters.get("regroup_threads", 0)
        blocks = parameters.get("coarsen_blocks", 1)
        assert item.identifier.endswith(":coarsened") == (blocks > 1)
        choices.add((mode, shuffle, threads, blocks))
        return Measurement(
            0.5 if (mode, shuffle, blocks) == ("loads", True, 2) else 1.0, blocks != 4
        )

    result = tune(
        kind,
        p,
        [Workload("decode")],
        measure,
        catalog=catalog,
        **caps,
        budget=60,
        width=2,
        cover_implementations=True,
    )
    widths = (0, 64, 256) if kind in ("packed_ffn", "packed_vector") else (0, 64, 128)
    modes = (
        ("portable", "native", "loads")
        if vector
        else ("portable", "native", "fields", "native-fields", "loads", "both")
    )
    assert choices == {
        (mode, shuffle, threads, blocks)
        for mode in modes
        for shuffle in (True, False)
        for threads, blocks in ([(t, 1) for t in widths] + [(0, 2), (0, 4)])
    }
    assert result.implementation.endswith(":coarsened")
    assert result.schedule == dict(permute=True, packed_mode="loads", coarsen_blocks=2)


@pytest.mark.parametrize("decode", [True, False])
def test_attention_tile_specialization_preserves_bound_schedule_and_abi(decode):
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference", phase="decode" if decode else "prefill")
    params = dict(
        r=1 if decode else 32,
        h=4,
        kh=1,
        d=64,
        capacity=128,
        kv_dtype="float16",
        unit_scales=True,
        optimized=True,
        splits=8,
    )
    if decode:
        kind = "attention_partial"
        names = ("q", "kc", "vc", "ks", "vs", "out", "positions", "enabled")
        schedule = dict(implementation="attention.webgpu.channel_decode", key_rows=16)
    else:
        kind = "window_attention"
        names = ("q", "kc", "vc", "positions", "enabled", "out")
        params.update(chunk=32, query_rows=4, key_rows=32, window=0)
        schedule = dict(implementation="attention.webgpu.window_attention")
    graph(kind, params, *(graph.buffer(n, (1,), "float32") for n in names))
    caps = dict(provider="hip", target="gfx1031")
    policy = {"attention": {"specialize_tiles": True}}
    assert policy in candidates(graph, **caps)
    assert policy not in candidates(graph, provider="webgpu", target=None)

    def rewrite(choice):
        selected = SimpleNamespace(select=lambda *a, **kw: choice)
        return lower(
            Graph.from_metadata(graph.metadata()),
            schedules=selected,
            policy=policy,
            **caps,
        )[0].calls[0]

    result = rewrite(schedule)
    assert result.kind == "tile_" + kind
    assert result.arguments == names
    assert graph_outputs(result, contract="reference") == ("out",)
    specialized = Graph.from_metadata(graph.metadata())
    specialized.replace_calls([result])
    grouped = {"attention": {"group_tile_loads": True}}
    assert grouped in candidates(specialized, **caps)
    for mode in ("masked", "full", "bounded"):
        choice = dict(implementation="attention.hip." + result.kind, tile_loads=mode)
        selected = SimpleNamespace(select=lambda *a, choice=choice, **kw: choice)
        physical = lower(
            Graph.from_metadata(specialized.metadata()),
            schedules=selected,
            policy=grouped,
            **caps,
        )[0].calls[0]
        if mode == "masked":
            assert physical == result
        else:
            assert physical.kind == "grouped_" + kind
            assert physical.parameters == dict(result.parameters, copy_mode=mode)
            assert physical.arguments == names
            assert graph_outputs(physical, contract="reference") == ("out",)
            grouped_graph = Graph.from_metadata(specialized.metadata())
            grouped_graph.replace_calls([physical])
            pipelined = {"attention": {"pipeline_tiles": True}}
            assert pipelined in candidates(grouped_graph, **caps)
            assert pipelined not in candidates(
                grouped_graph, provider="hip", target="gfx1100"
            )
            for width in (1, 2, 4, 8, True, 3):
                selection = dict(
                    implementation="attention.hip." + physical.kind, copy_elements=width
                )
                selected = SimpleNamespace(select=lambda *a, s=selection, **kw: s)
                updated = lower(
                    Graph.from_metadata(grouped_graph.metadata()),
                    schedules=selected,
                    policy=pipelined,
                    **caps,
                )[0].calls[0]
                if type(width) is not int or width == 3 or (width == 8 and decode):
                    assert updated == physical
                else:
                    assert updated.kind == "pipelined_" + kind
                    assert updated.arguments == names
                    assert updated.parameters == dict(
                        physical.parameters, copy_elements=width
                    )
                    assert graph_outputs(updated, contract="reference") == ("out",)
            grouped_graph.replace_buffer("out", alias_of="kc")
            assert (
                lower(grouped_graph, policy=pipelined, **caps)[0].calls[0] == physical
            )
    assert rewrite(dict(schedule, key_rows=64)) == graph.calls[0]
    graph.replace_buffer("out", alias_of="kc")
    assert rewrite(schedule) == graph.calls[0]


def _unpack_graph():
    from akas.graph import Graph

    graph = Graph(contract="reference", phase="prefill")
    graph(
        "linear",
        dict(
            r=128,
            k=256,
            o=256,
            ggml=True,
            type=2,
            q16=True,
            integer={"fixed_residual": False},
        ),
        graph.buffer("packed", (16384,), "uint32"),
        graph.buffer("scales", (2048,), "float32"),
        graph.buffer("sums", (2048,), "int32"),
        graph.buffer("weight", (9216,), "uint32", role="weight"),
        graph.buffer("projected", (32768,), "float32"),
    )
    graph(
        "add",
        dict(r=128, c=256),
        graph.buffer("skip", (32768,), "float32"),
        graph.buffers["projected"],
        graph.buffer("residual", (32768,), "float32"),
    )
    graph(
        "rms",
        dict(r=128, c=256, eps=1e-5),
        graph.buffers["residual"],
        graph.buffer("scale", (256,), "float32", role="weight"),
        graph.buffer("normalized", (32768,), "float32"),
    )
    for name in ("gate", "up"):
        graph(
            "dequantize_ggml",
            dict(r=64, k=256, type=2, output_dtype="float16"),
            graph.buffer(name, (2304,), "uint32", role="weight"),
            graph.buffer(name + "_half", (64, 256), "float16"),
        )
    return graph


@pytest.mark.parametrize("heads", [(32,), (32, 8)])
def test_rotary_fusion_requires_private_heads_and_independent_motion(heads):
    from dataclasses import replace
    from akas.compilation.policy import candidates, lower
    from akas.compilation.regions import _rotary_sources
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference", phase="decode")
    pos = graph.buffer("positions", (1,), "int32", role="state")
    for h in heads:
        graph(
            "rms",
            dict(r=h, c=64, eps=1e-6),
            graph.buffer(f"x{h}", (h * 64,), "float32"),
            graph.buffer(f"w{h}", (64,), "float32", role="weight"),
            graph.buffer(f"tmp{h}", (h * 64,), "float32"),
        )
    for h in heads:
        graph(
            "rope",
            dict(r=1, d=64, h=h, provider="webgpu", position_limit=131072, theta=1e7),
            f"tmp{h}",
            graph.buffer(f"out{h}", (1, h * 64), "float32"),
            pos,
        )
    caps = dict(provider="hip", target="gfx1031")
    policy = {"attention": {"fuse_rotary": True}}
    assert policy in candidates(graph, **caps)

    def rewrite(g, impl="attention.reference"):
        def select(kind, p, **kw):
            if kind == "rope":
                return dict(implementation=impl)
            return dict(
                implementation="normalization.webgpu.parallel-subgroup", sg=p["r"] == 8
            )

        return lower(
            Graph.from_metadata(g.metadata()),
            policy=policy,
            schedules=SimpleNamespace(select=select),
            **caps,
        )[0]

    fused = rewrite(graph)
    assert len(fused.calls) == len(heads)
    sources, sites = _rotary_sources({"forward": graph.metadata()}, fused)
    assert len(sources) == len(heads) and len(sites) == 1
    for h, c in zip(heads, fused.calls, strict=True):
        assert c.kind == "rms_rope" and c.parameters["norm_algorithm"] == (
            "subgroup" if h == 8 else "parallel-tree"
        )
        assert graph_outputs(c, contract="reference") == (f"out{h}",)
        assert f"tmp{h}" not in fused.buffers
    assert rewrite(graph, "unknown").metadata() == graph.metadata()
    for name, change in [
        ("tmp32", dict(role="output")),
        ("positions", dict(dtype="float32")),
        ("out32", dict(alias_of="x32")),
    ]:
        altered = Graph.from_metadata(graph.metadata())
        altered.replace_buffer(name, **change)
        assert rewrite(altered).metadata() == altered.metadata()
    modified = Graph.from_metadata(graph.metadata())
    modified.replace_calls(
        [replace(modified.calls[0], label="observe"), *modified.calls[1:]]
    )
    assert rewrite(modified).metadata() == modified.metadata()
    graph.buffer("alias", (2048,), "float32", alias_of="tmp32")
    assert rewrite(graph).metadata() == graph.metadata()


def test_half_epilogue_requires_private_storage_and_independent_motion():
    from dataclasses import replace
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = _unpack_graph()
    graph(
        "linear_half_input",
        dict(r=128, k=256),
        graph.buffers["normalized"],
        graph.buffer("half", (32768,), "float16"),
    )
    policy = {"linear": {"fuse_half_input": True}}
    caps = dict(provider="hip", target="gfx1031")
    assert policy in candidates(graph, **caps)

    def rewrite(g, **schedule):
        return lower(
            Graph.from_metadata(g.metadata()),
            policy=policy,
            schedules=SimpleNamespace(select=lambda *a, **kw: schedule),
            **caps,
        )[0]

    for sg in (True, False):
        result = rewrite(
            graph, implementation="normalization.webgpu.parallel-subgroup", sg=sg
        )
        assert len(result.calls) == 5
        assert result.calls[3:] == graph.calls[3:5]
        fused = result.calls[2]
        assert fused.kind == "rms_half_input" and fused.arguments == (
            "residual",
            "scale",
            "half",
        )
        assert fused.parameters["norm_algorithm"] == (
            "subgroup" if sg else "parallel-tree"
        )
        assert graph_outputs(fused, contract="reference") == ("half",)
        assert "normalized" not in result.buffers
    assert rewrite(graph, implementation="unknown").metadata() == graph.metadata()
    for name in ("normalized", "half"):
        altered = Graph.from_metadata(graph.metadata())
        altered.replace_buffer(name, role="output")
        assert rewrite(altered).metadata() == altered.metadata()
    for index, fields in (
        (2, dict(label="observed")),
        (5, dict(parameters=dict(r=8, k=256))),
        (4, dict(arguments=("up", "half"))),
        (4, dict(arguments=("normalized", "up_half"))),
    ):
        altered = Graph.from_metadata(graph.metadata())
        altered.calls[index] = replace(altered.calls[index], **fields)
        assert rewrite(altered).metadata() == altered.metadata()
    graph.bind_requests(inputs={}, prediction="normalized")
    assert rewrite(graph).metadata() == graph.metadata()
    graph.request = None
    graph.view("view", graph.buffers["normalized"], (128, 256))
    assert rewrite(graph).metadata() == graph.metadata()


@pytest.mark.parametrize("fault", [None, "scratch", "intermediate", "input"])
def test_staged_chain_checks_intermediates_and_cleanup(monkeypatch, fault):
    from contextlib import nullcontext
    import numpy as np
    from akas.compilation import staged
    from akas.graph import Call
    from akas.validation import ValidationCase
    from akas.memory import transfer
    from tensor.compiler import tuning

    p = dict(paired=False)
    old = [
        Call("rms", p, ("x", "scale", "y")),
        Call("linear", p, ("y", "weight", "out")),
    ]
    new = [
        Call("overlap_rms", p, (*old[0].arguments, "weight", "scratch")),
        Call("overlap_linear", p, (*old[1].arguments, "scratch")),
    ]
    released = []

    def upload(value):
        v = value.copy()
        return SimpleNamespace(
            value=v, to_numpy=v.copy, release=lambda: released.append(1)
        )

    def load(call):
        def bind(*args):
            def run():
                x, w, y, *tail = [a.value for a in args]
                y[:] = x * w
                if call == new[0]:
                    tail[1][:] = tail[0] + int(fault == "scratch")
                if call == new[1]:
                    # Corrupt only after the final output has been computed.
                    if fault == "intermediate":
                        x[:] = 0
                    if fault == "input":
                        w[:] = 0

            return SimpleNamespace(submit=run)

        return nullcontext(
            SimpleNamespace(
                bind=bind,
                manifest=dict(arguments=[dict(name=n) for n in call.arguments]),
            )
        )

    def case(kind, params, sig):
        values = {s["name"]: np.array([2], dtype="float32") for s in sig}
        return ValidationCase(values, values)

    def reset(device, updates):
        for buf, value in updates:
            np.copyto(buf.value, value)

    def measure(device, launch, **kw):
        kw["reset"]()
        launch()
        return {}

    device = SimpleNamespace(load=load, from_numpy=upload)
    monkeypatch.setattr(staged, "artifact_path", lambda folder, c: c)
    monkeypatch.setattr(staged, "validation", case)
    monkeypatch.setattr(transfer, "write_many", reset)
    monkeypatch.setattr(tuning, "measure", measure)
    monkeypatch.setattr(
        staged.ExecutionPlan,
        "capture",
        lambda plan, resources: nullcontext(SimpleNamespace(launch=plan.submit)),
    )
    args = (
        device,
        None,
        old,
        new,
        {c.key: c for c in old},
        {c.key: c for c in new},
        SimpleNamespace(warmup=1, samples=3, repeats=1, timer=lambda: tuning.measure),
        lambda: None,
    )
    if fault:
        with pytest.raises(ValueError, match=fault):
            staged._compare(*args)
    else:
        row = staged._compare(*args)
        assert row["outputs"].keys() == {"y", "out"}
        assert row["scratch"].keys() == {"scratch"}
        assert [tuple(pair) for pair in row["timings"]] == list(row["orders"])
    assert len(released) == 6


def test_sequence_requires_distinct_checked_calls_and_consistent_ranking():
    from dataclasses import asdict
    from akas.compilation.regions import _sequence_evidence
    from akas.compilation.tuning import SearchSettings, regional_timing

    options = dict(
        cache_working_set_bytes=48, cover_implementations=True, hip_sequence=True
    )
    settings = asdict(SearchSettings(**options))
    for changes in (
        dict(hip_sequence=1),
        dict(hip_events=True),
        dict(cover_implementations=False),
        dict(cache_working_set_bytes=0),
        dict(decode_positions=[32]),
    ):
        with pytest.raises(ValueError):
            SearchSettings(**dict(options, **changes))
    signature = [dict(name=n, dtype="float32", shape=(4,)) for n in ("x", "out")]
    timing = dict(
        execution="disjoint-graph",
        protocol="hip-graph-sequence-v1",
        metric="per_call_seconds",
        input_bytes=16,
        output_bytes=16,
        target_bytes=48,
        calls=3,
        verified_outputs=6,
        warmup=1,
        repeats=3,
        samples=3,
        reference_sha256="ref",
        median_seconds=1.0,
        per_call_seconds=[1.0, 1.0, 2.0],
        graph_seconds=[3.0, 3.0, 6.0],
        intervals_seconds=[[2.0, 3.0, 4.0], [3.0] * 3, [6.0] * 3],
    )
    assert regional_timing(timing) == ("per_call_seconds", 1, 3, 3, 3, 16, 16, 48)
    for change in (
        dict(calls=4),
        dict(verified_outputs=3),
        dict(protocol=None),
        dict(graph_seconds=[3.0, 6.0]),
        dict(graph_seconds=[3.0, 3.0, 5.0]),
        dict(intervals_seconds=[[0.0, 3.0, 6.0], [3.0] * 3, [6.0] * 3]),
        dict(intervals_seconds=[[3.0], [3.0] * 3, [6.0] * 3]),
        dict(median_seconds=2.0),
        dict(input_bytes=-1),
    ):
        with pytest.raises(ValueError):
            regional_timing(dict(timing, **change))
    result = dict(reference_sha256="ref", candidate_sha256="ref", bitwise=True)
    winner = dict(
        timing=timing,
        bitwise_outputs=dict(out=result),
        status="passed",
        bitwise_reference_sha256="source",
    )
    control = dict(
        winner,
        timing=dict(
            timing,
            graph_seconds=[6.0] * 3,
            intervals_seconds=[[6.0] * 3] * 3,
            per_call_seconds=[2.0] * 3,
            median_seconds=2.0,
        ),
    )
    op = dict(
        candidates=[control, winner], selected=dict(measurements=[1.0], score=0.5)
    )
    assert _sequence_evidence(op, [winner], settings, signature)
    assert not _sequence_evidence(op, [control], settings, signature)
    assert not _sequence_evidence(op, [winner, winner], settings, signature)
    for change in (
        dict(reference_sha256="other"),
        dict(warmup=4),
        dict(output_bytes=8),
    ):
        altered = dict(control, timing=dict(control["timing"], **change))
        assert not _sequence_evidence(
            dict(op, candidates=[altered, winner]), [winner], settings, signature
        )


def test_regional_timing_keeps_event_intervals_separate():
    from akas.compilation.tuning import SearchSettings, regional_timing
    from akas.compilation.staged import _select
    from tensor.compiler import tuning

    settings = SearchSettings(hip_events=True, cache_working_set_bytes=192 * 1024**2)
    assert settings.timer() is tuning.measure_hip
    assert SearchSettings().timer() is tuning.measure
    with pytest.raises(ValueError, match="conditioning"):
        SearchSettings(hip_events=True)
    base = dict(warmup=1, samples=3, repeats=2)
    ordered = dict(
        base,
        protocol="hip-stream-events-v1",
        metric="gpu_seconds",
        gpu_seconds=[2, 3, 1],
        intervals_seconds=[[1, 3], [3, 3], [1, 1]],
        median_gpu_seconds=2,
        median_seconds=2,
    )
    staged = dict(
        ordered,
        gpu_seconds=[1] * 3,
        intervals_seconds=[[1, 1]] * 3,
        median_gpu_seconds=1,
        median_seconds=1,
    )
    assert regional_timing(ordered) == ("gpu_seconds", 1, 3, 2)
    for bad in (
        dict(protocol="cuda"),
        dict(intervals_seconds=[]),
        dict(gpu_seconds=[2] * 3),
        dict(median_gpu_seconds=1),
        dict(repeats=1),
        dict(intervals_seconds=[[0, 4], [3, 3], [1, 1]]),
        dict(intervals_seconds=[[True, 3], [3, 3], [1, 1]]),
        dict(intervals_seconds=[None, [3, 3], [1, 1]]),
        dict(gpu_seconds=[2, 3, True]),
    ):
        with pytest.raises(ValueError):
            regional_timing(dict(ordered, **bad))
    other = dict(
        base, metric="completed_seconds", completed_seconds=[1] * 3, median_seconds=1
    )
    with pytest.raises(ValueError, match="inconsistent"):
        _select(
            [dict(ordered=ordered, staged=staged), dict(staged=other, ordered=ordered)],
            [{}],
        )


def test_chain_selection_requires_both_measurement_orders():
    from akas.compilation.staged import _select

    def sample(n):
        return dict(
            warmup=1,
            samples=3,
            repeats=1,
            metric="completed_seconds",
            completed_seconds=[n] * 3,
            median_seconds=n,
        )

    fast = dict(ordered=sample(2), staged=sample(1))
    candidate = dict(
        occupancy_matches_query=True,
        active_blocks_per_multiprocessor=4,
        occupancy_bound=dict(active_blocks_per_multiprocessor=4),
        hsaco=dict(sgpr_spill_count=0, vgpr_spill_count=0),
    )
    reverse = dict(staged=sample(1), ordered=sample(2))
    assert _select([fast, reverse], [candidate]) == "staged"
    with pytest.raises(ValueError, match="missing staged comparison"):
        _select([fast, fast], [candidate])
    for n in (2, 3):
        slower = dict(staged=sample(n), ordered=sample(2))
        for pairs in ([fast, slower], [dict(fast, staged=sample(n)), reverse]):
            assert _select(pairs, [candidate]) == "ordered graph retained"
    assert (
        _select(
            [fast, reverse], [candidate, dict(candidate, occupancy_matches_query=False)]
        )
        == "unverified residency"
    )
    assert (
        _select(
            [fast, reverse],
            [dict(candidate, hsaco=dict(candidate["hsaco"], vgpr_spill_count=1))],
        )
        == "register spills"
    )
    for invalid in (
        dict(median_seconds=2),
        dict(completed_seconds=[]),
        dict(warmup=2),
        dict(metric="gpu_seconds"),
    ):
        bad = dict(reverse, staged=dict(reverse["staged"], **invalid))
        with pytest.raises(ValueError):
            _select([fast, bad], [candidate])


def test_cast_unpack_ownership_and_fallback():
    pytest.importorskip("tilelang")
    from dataclasses import replace
    from akas.compilation.policy import candidates, lower
    from akas.compilation.regions import _apply_partitions, _verify_horizontal
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = _unpack_graph()
    graph(
        "linear_half_input",
        dict(r=128, k=256),
        graph.buffers["normalized"],
        graph.buffer("half", (32768,), "float16"),
    )
    caps = dict(provider="hip", target="gfx1031")
    policy = {"linear": {"interleave_unpack": "cast"}}
    assert policy in candidates(graph, **caps)
    assert policy not in candidates(graph, provider="hip", target="gfx1100")

    def rewrite(g):
        return lower(Graph.from_metadata(g.metadata()), policy=policy, **caps)[0]

    result = rewrite(graph)
    fused = result.calls[-1]
    assert fused.kind == "cast_unpack"
    assert result.calls[:-1] == graph.calls[:3]
    assert graph_outputs(fused, contract="reference") == (
        "gate_half",
        "up_half",
        "half",
    )
    from akas.kernels.definition import define
    from akas.ops.planning import validation
    from tensor.compiler.frontend.signature import frontend_arguments

    kernel = define(
        dict(kind=fused.kind, parameters=fused.parameters), dict(cycles=16), caps
    )
    case = validation(fused.kind, fused.parameters, frontend_arguments(kernel, {}))
    assert case.comparators.keys() == {"arg1", "arg3", "arg5"}
    for name, compare in case.comparators.items():
        ref = case.expected[name]
        compare(ref, ref)
        bad = ref.copy()
        bad.view("uint16").flat[0] ^= 1
        with pytest.raises(AssertionError):
            compare(bad, ref)
    for accept in (True, False):
        result = rewrite(graph)
        data = dict(
            forward=graph.metadata(),
            kernels={c.key: {} for c in graph.calls},
            region_partitions={
                fused.key: dict(launches=[(0, 1, 2)] if accept else [(0,), (1,), (2,)])
            },
        )
        data["horizontal_sources"] = _verify_horizontal(data, None, result, None)
        assert data["horizontal_sources"][fused.key] == tuple(
            c.key for c in graph.calls[3:]
        )
        additions = dict(
            kernels={fused.key: {}}, tuning=dict(operations=[dict(key=fused.key)])
        )
        _apply_partitions(data, result, additions)
        assert result.calls == (rewrite(graph).calls if accept else graph.calls)
        assert (fused.key in data["horizontal_sources"]) == accept
        assert ("rejected_search" in data["region_partitions"][fused.key]) != accept
    for i, fields in (
        (3, dict(label="observe")),
        (4, dict(arguments=("up", "gate_half"))),
        (5, dict(parameters=dict(r=127, k=256))),
    ):
        changed = Graph.from_metadata(graph.metadata())
        changed.calls[i] = replace(changed.calls[i], **fields)
        assert rewrite(changed).calls == changed.calls
    for name in fused.arguments:
        changed = Graph.from_metadata(graph.metadata())
        changed.replace_buffer(name, role="state")
        assert rewrite(changed).calls == changed.calls


@pytest.mark.parametrize("option", ["parallel_unpack", "interleave_unpack"])
def test_parallel_unpack_motion_and_output_contract(option):
    from dataclasses import replace
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = _unpack_graph()
    policy = {"linear": {option: True}}
    caps = dict(provider="hip", target="gfx1031")
    assert policy in candidates(graph, **caps)

    def rewrite(layout):
        def select(*args, **kwargs):
            return dict(
                implementation="linear.webgpu.two_component", integer_layout=layout
            )

        return lower(
            Graph.from_metadata(graph.metadata()),
            policy=policy,
            schedules=SimpleNamespace(select=select),
            **caps,
        )[0]

    result = rewrite(1)
    fused, add, norm = result.calls
    assert [add, norm] == graph.calls[1:3]
    assert fused.kind == (
        "parallel_unpack" if option == "parallel_unpack" else "interleaved_unpack"
    )
    assert graph_outputs(fused, contract="reference") == (
        "projected",
        "gate_half",
        "up_half",
    )
    assert rewrite(0).metadata() == graph.metadata()
    with pytest.raises(ValueError, match="HIP reference"):
        lower(graph, policy=policy, provider="cuda")
    for index in (0, 1, 2, 3, 4):
        original = graph.calls[index]
        graph.calls[index] = replace(original, label="observable")
        assert rewrite(1).metadata() == graph.metadata()
        graph.calls[index] = original
    graph.replace_buffer("skip", role="state")
    assert rewrite(1).metadata() == graph.metadata()
    graph.replace_buffer("skip", role="scratch")
    graph.replace_buffer("up", alias_of="gate")
    assert rewrite(1).metadata() == graph.metadata()
    graph.replace_buffer("up", alias_of=None)
    graph.replace_buffer("up_half", shape=(16384,))
    assert rewrite(1).metadata() == graph.metadata()


@pytest.mark.parametrize(
    "launches", [[(0, 1, 2)], [(0,), (1,), (2,)], [(0, 1), (2,)], None]
)
def test_partition_publication(launches):
    from akas.compilation.policy import lower
    from akas.compilation.regions import _apply_partitions
    from akas.graph import Graph

    original = _unpack_graph()
    original.replace_calls(list(original.calls) * 2)
    graph, _ = lower(
        Graph.from_metadata(original.metadata()),
        policy={"linear": {"interleave_unpack": True}},
        provider="hip",
        target="gfx1031",
    )
    proposed = list(graph.calls)
    key = graph.calls[0].key
    decisions = {key: dict(launches=launches)} if launches else {}
    data = dict(
        forward=original.metadata(),
        region_partitions=decisions,
        horizontal_sources={key: [c.key for c in original.calls[:5]]},
    )
    op = dict(key=key, candidates=["measured"])
    additions = dict(
        kernels={key: dict(sha256="retained")}, tuning=dict(operations=[op])
    )
    if launches is None or len(launches) == 2:
        with pytest.raises(ValueError, match="missing or partial"):
            _apply_partitions(data, graph, additions)
        assert graph.calls == proposed
        return
    _apply_partitions(data, graph, additions)
    if len(launches) == 3:
        assert graph.calls == original.calls
        assert key not in data["horizontal_sources"]
        assert decisions[key]["rejected_search"] == op
        assert decisions[key]["rejected_kernel"] == additions["kernels"][key]
    else:
        assert graph.calls == proposed
        assert key in data["horizontal_sources"]


@pytest.mark.parametrize("rows,words", [(1, 1024), (8, 256), (32, 512)])
def test_packed_ffn_prefix_policy(rows, words):
    pytest.importorskip("tilelang")
    import numpy as np
    from tensor.compiler.frontend.signature import frontend_arguments
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.kernels.definition import define
    from akas.ops.planning import validation, graph_outputs

    graph = Graph(contract="reference", phase="prefill")
    p = dict(r=rows, k=256, o=256, ggml=True, type=2)
    x = graph.buffer("x", (rows * 256,), "float32")
    y = graph.buffer("y", (rows * 256,), "float16" if rows > 1 else "float32")
    if rows > 1:
        p.update(half_accum=True, input_dtype="float16")
        graph("linear_half_input", dict(r=rows, k=256), x, y)
    else:
        scale = graph.buffer("scale", (256,), "float32", role="weight")
        graph("rms", dict(r=1, c=256, eps=1e-5), x, scale, y)
    weights = [
        graph.buffer(n, (256 * 256 // 32 * 18 // 4,), "uint32", role="weight")
        for n in ("gate", "up")
    ]
    graph("ffn", p, y, *weights, graph.buffer("out", (rows * 256,), "float32"))
    caps = dict(provider="hip", target="gfx1031")
    settings = dict(interleave_unpack=True, packed_prefix_words=words)
    assert {"linear": settings} in candidates(graph, **caps)

    def rewrite(**changes):
        return lower(
            Graph.from_metadata(graph.metadata()),
            policy={"linear": {**settings, **changes}},
            **caps,
        )[0]

    first, last = rewrite().calls
    assert first.kind == "prefix_prepare" and last.kind == "prefix_ffn"
    assert graph_outputs(first, contract="reference") == ("y", *last.arguments[-2:])
    assert graph_outputs(last, contract="reference") == ("out",)
    for c in (first, last):
        f = define(dict(kind=c.kind, parameters=c.parameters), {}, caps)
        case = validation(c.kind, c.parameters, frontend_arguments(f, {}))
        for j, w in enumerate(("w", "w2")):
            if c == first:
                idx = len(c.arguments) - 4 + 2 * j
                np.testing.assert_array_equal(
                    case.expected[f"arg{idx + 1}"], case.arguments[f"arg{idx}"][:words]
                )
            else:
                np.testing.assert_array_equal(
                    case.arguments[f"staged{j}"], case.arguments[w][:words]
                )
    for invalid in (True, 0, 128, 2048):
        with pytest.raises(ValueError):
            rewrite(packed_prefix_words=invalid)
    graph.replace_buffer("up", alias_of="gate")
    assert rewrite().metadata() == graph.metadata()
    graph.replace_buffer("up", alias_of=None, role="state")
    assert rewrite().metadata() == graph.metadata()


@pytest.mark.parametrize("tail", [7, 21, 168])
def test_nested_unpack_requires_equal_subdivisions(tail):
    pytest.importorskip("tilelang")
    from akas.kernels.definition import define
    from akas.kernels.registry import candidates
    from akas.compilation.policy import lower
    import tvm

    caps = dict(provider="hip", target="gfx1031")
    graph, _ = lower(
        _unpack_graph(), policy={"linear": {"interleave_unpack": "nested"}}, **caps
    )
    call = graph.calls[0]
    assert call.kind == "interleaved_unpack" and call.parameters["nested"] is True

    def choices(p):
        return {
            x.identifier for x in candidates(call.kind, p, contract="reference", **caps)
        }

    assert choices(call.parameters) == {"linear.hip.interleaved_unpack"}
    params = dict(call.parameters, unpack_rows=2688)
    assert choices(params) == {
        "linear.hip.interleaved_unpack",
        "linear.hip.nested_unpack",
    }
    kernel = define(
        dict(kind=call.kind, parameters=params), dict(tail_cycles=tail), caps
    )
    assert tvm.tirx.analysis.verify_ssa(kernel)
    assert int(kernel.body.block.body.extent) == 16 + 2 * 2688


@pytest.mark.parametrize("cycles", [None, 2, 4, 8, 16, "full"])
def test_parallel_unpack_exact_half_checks(cycles):
    pytest.importorskip("tilelang")
    from tensor.compiler.frontend.signature import frontend_arguments
    from akas.compilation.policy import lower
    from akas.kernels.definition import define
    from akas.ops.planning import validation

    caps = dict(provider="hip", target="gfx1031")
    policy = (
        {"parallel_unpack": True}
        if cycles is None
        else {"interleave_unpack": True, "overlap_blocks": 8}
    )
    graph, _ = lower(_unpack_graph(), policy={"linear": policy}, **caps)
    call = graph.calls[0]
    kernel = define(
        dict(kind=call.kind, parameters=call.parameters),
        {"interleave": True} if cycles is None else {"cycles": cycles},
        caps,
    )
    case = validation(call.kind, call.parameters, frontend_arguments(kernel, {}))
    assert set(case.comparators) == {"arg6", "arg8"}
    for name, check in case.comparators.items():
        expected = case.expected[name]
        actual = expected.copy()
        check(actual, expected)
        actual.view("uint16")[0, 0] ^= 1
        with pytest.raises(AssertionError):
            check(actual, expected)


def test_projection_prefix_contract_and_fallback():
    from akas.compilation.policy import candidates, lower
    from akas.graph import Graph
    from akas.ops.planning import graph_outputs

    graph = Graph(contract="reference")
    raw = graph.buffer("raw", (256,), "float32")
    scale = graph.buffer("scale", (256,), "float32", role="weight")
    x = graph.buffer("x", (256,), "float32")
    graph("rms", dict(r=1, c=256, eps=1e-5), raw, scale, x)
    for i in range(2):
        w = graph.buffer(f"w{i}", (36 * 16,), "uint32", role="weight")
        y = graph.buffer(f"y{i}", (16,), "float32")
        graph("linear", dict(r=1, k=256, o=16, ggml=True, type=2), x, w, y)

    def rewrite(words, schedules=None):
        return lower(
            Graph.from_metadata(graph.metadata()),
            policy={
                "linear": {
                    "parallel_projections": True,
                    "projection_prefix_words": words,
                }
            },
            provider="hip",
            target="gfx1031",
            schedules=schedules,
        )[0]

    policies = candidates(graph, provider="hip", target="gfx1031")
    for policy in (p for p in policies if set(p) == {"linear"}):
        assert {**policy, "dispatch": {"queues": 2}} in policies
    staged = rewrite(65)
    a, b = staged.calls
    assert (a.kind, b.kind) == ("rms_projection_prefix", "parallel_linear")
    assert graph_outputs(a, contract="reference") == ("x", *b.arguments[-2:])
    assert graph_outputs(b, contract="reference") == ("y0", "y1")
    assert all(staged.buffers[n].shape == (65,) for n in b.arguments[-2:])
    assert rewrite(577).calls[0].kind == "rms"
    unsupported = SimpleNamespace(
        select=lambda *args, **kwargs: {"implementation": "unknown"}
    )
    assert rewrite(65, unsupported).metadata() == graph.metadata()

    def vector(kind, *args, **kwargs):
        if kind == "rms":
            return {
                "implementation": "normalization.webgpu.parallel-subgroup",
                "sg": False,
            }
        return {
            "implementation": "linear.webgpu.packed:vector-decode",
            "decode_layout": 0,
        }

    a, b = rewrite(65, SimpleNamespace(select=vector)).calls
    assert a.parameters["norm_algorithm"] == "parallel-tree"
    assert b.parameters["algorithms"] == ["vector128", "vector128"]
    for invalid in (True, -1, 16385):
        with pytest.raises(ValueError, match="projection prefix"):
            rewrite(invalid)
    graph.replace_buffer("w1", shape=(15 * 36,))
    assert rewrite(65).metadata() == graph.metadata()


@pytest.mark.skipif(
    os.environ.get("AKAS_HIP_DISPATCH") != "1", reason="local HIP program"
)
def test_lfm2_replay_matches_ordered_graph(monkeypatch):
    """Rebind only the queue policy; compare identical binaries and request IDs."""
    import numpy as np
    import tensor

    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest
    from akas.benchmarking.session import Session
    from tools.lfm2_hip_benchmark import PROFILE
    from tools.model_benchmark import device_for, prompts

    assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
    metadata = dict(
        purpose="diagnostic",
        provider="hip",
        target=PROFILE.target,
        model=PROFILE.model,
        protocol="hip-graph-correctness-v1",
        checkpoint_sha256=PROFILE.checkpoint_sha256,
        queues=[1, 2, 3],
        phases=[],
        prompt=prompts(32, PROFILE.vocab),
    )
    recorder = Recorder(
        Path("build/hip-dispatch-history"),
        metadata,
        dependency_sources={"tensor": Path(tensor.__file__).resolve().parents[2]},
        change="Compare ordered and dependency-scheduled HIP graph replay",
    )
    print("HIP dispatch diagnostic", recorder.id)
    row = dict(case=dict(batch=1, prompt=32, generated=9), status="error", samples=[])
    original = Forward._dispatch_options

    def replay(queues):
        def scheduled(self, manifest):
            return original(
                self, {**manifest, "dispatch": {"version": 1, "queues": queues}}
            )

        if queues > 1:
            monkeypatch.setattr(Forward, "_dispatch_options", scheduled)
        with (
            device_for(PROFILE) as device,
            PROFILE.model_class(
                PROFILE.checkpoint,
                PROFILE.program,
                device,
                checkpoint_options={"tokenizer": False},
                graphs=True,
            ) as model,
            Session(model, batch=1, chunk=32) as session,
        ):
            metadata["device"] = dict(device.info)
            results = []
            for _ in range(2):
                session.reset()
                output = [int(session.prefill(metadata["prompt"])[0])]
                for _ in range(8):
                    output.append(int(session.step([output[-1]])[0]))
                logits = session.read_feature("logits").copy()
                assert np.isfinite(logits).all()
                results.append((output, logits))
            for frame in model.batches.frames.values():
                groups = getattr(frame.forward.graph, "groups", ())
                calls = frame.forward.definition.calls
                plan = getattr(frame.forward.graph, "plan", None)
                metadata["phases"].append(
                    dict(
                        queues=queues,
                        launches=len(frame.forward.plan),
                        parallel_groups=sum(len(g) > 1 for g in groups),
                        groups=[
                            [(i, calls[i].kind) for i in group]
                            for group in groups
                            if len(group) > 1
                        ],
                        cross_queue_waits=(
                            sum(len(s.waits) for s in plan.submissions)
                            + len(plan.joins)
                            if plan
                            else 0
                        ),
                    )
                )
            return results

    try:
        recorder.program(PROFILE.program)
        results = [sample for width in metadata["queues"] for sample in replay(width)]
        assert all(p["parallel_groups"] for p in metadata["phases"] if p["queues"] > 1)
        for output, logits in results:
            assert output == results[0][0]
            np.testing.assert_array_equal(
                logits.view(np.uint8), results[0][1].view(np.uint8)
            )
        row.update(status="ok", output_ids=results[0][0], bitwise_logits=True)
    except BaseException as exc:
        row["error"] = str(exc)
        raise
    finally:
        record = recorder.update(
            dict(schema="akas.benchmark.v1", metadata=metadata, results=[row]),
            final=True,
        )
    assert record["status"] == "passed"


def _clock_intervals(pairs, timing, hz):
    """Compare each outer event interval to its own two in-graph timestamps."""
    if type(hz) is not int or hz <= 0:
        raise ValueError("invalid device clock frequency")
    events = [v for sample in timing["intervals_seconds"] for v in sample]
    if len(pairs) != len(events) + 1:
        raise ValueError("expected one warmup and one clock pair per interval")
    ticks = []
    previous = None
    for start, end in pairs:
        span = (end - start) % 2**32
        if not 0 < span < 2**31 or (
            previous is not None and not 0 < (start - previous) % 2**32 < 2**31
        ):
            raise ValueError("stale, unordered or ambiguous clock readings")
        ticks.append(span)
        previous = end
    # Preserve all intervals. Allow one tick at each endpoint, plus 1 us
    # for event resolution. An outer event cannot exclude the inner work.
    short = [
        i
        for i, (outer, inner) in enumerate(zip(events, ticks[1:], strict=True))
        if (outer + 1e-6) * hz + 2 < inner
    ]
    return dict(warmup_ticks=ticks[0], elapsed_ticks=ticks[1:], short_intervals=short)


def test_clock_interval_attribution():
    timing = dict(intervals_seconds=[[2e-6, 10e-6], [1e-6, 8e-6]])
    pairs = [(2**32 - 150, 50), (100, 300), (301, 1301), (1302, 2102), (2103, 2903)]
    assert _clock_intervals(pairs, timing, 100_000_000) == dict(
        warmup_ticks=200, elapsed_ticks=[200, 1000, 800, 800], short_intervals=[2]
    )
    for bad in (
        pairs[:-1],
        pairs[:1] + pairs[:4],
        pairs[:-1] + [(2103, 2102)],
        pairs[:-1] + [(2103, 2103)],
    ):
        with pytest.raises(ValueError):
            _clock_intervals(bad, timing, 100_000_000)


def _clock_graph(recorder, plan, resources, reset, expected):
    """Bracket the unchanged FFN image with two ordered single-wave kernels."""
    from contextlib import ExitStack
    from hashlib import sha256

    from tensor.compiler.frontend.source import export_source
    from tensor.compiler.tuning import measure_hip
    from akas.compilation.emit import build_artifact
    from akas.compilation.tuning import regional_timing
    from akas.execution.plan import ExecutionPlan

    device = plan.device
    hz = device.wall_clock_hz()
    source = recorder.directory / "clock.py"
    source.write_bytes(
        export_source(
            "tensor.compiler.hip.resources",
            "clock_marker",
            dependencies=(),
            outputs=["ticks"],
        ).encode()
    )
    binary = source.with_suffix(".tbin")
    recorder.artifact(source, source.name)
    build_artifact(source, binary, provider="hip", target=device.info["arch"])
    recorder.artifact(binary, binary.name)
    isa = _retain_isa(binary, recorder, "clock")
    assert isa.count("s_memrealtime") == 1
    with device.load(binary) as clock, ExitStack() as stack:
        start = device.zeros(1, "uint32")
        stack.callback(start.release)
        end = device.zeros(1, "uint32")
        stack.callback(end.release)
        marked = ExecutionPlan(device)
        marked.bind(clock, (start,))
        marked.extend(plan)
        marked.bind(clock, (end,))
        graph = stack.enter_context(
            marked.capture(resources=(*resources, clock, start, end))
        )
        results = []
        for drain in (False, True):
            pairs = []
            launched = False

            def collect():
                pairs.append((int(start.to_numpy()[0]), int(end.to_numpy()[0])))
                assert expected()

            def prepare():
                nonlocal launched
                if launched:
                    collect()
                reset()
                if drain:
                    device.synchronize()
                launched = True

            timing = measure_hip(
                device, graph.launch, reset=prepare, warmup=1, samples=31, repeats=3
            )
            collect()
            assert regional_timing(timing) == ("gpu_seconds", 1, 31, 3)
            results.append(
                dict(
                    drain_before_start=drain,
                    timing=timing,
                    pairs=pairs,
                    **_clock_intervals(pairs, timing, hz),
                )
            )
    return dict(
        wall_clock_hz=hz,
        marker_sha256=sha256(binary.read_bytes()).hexdigest(),
        trials=results,
    )


@pytest.mark.skipif(
    os.environ.get("AKAS_HIP_CHECK_EVENTS") not in ("1", "clock"),
    reason="local frozen HIP program",
)
def test_conditioned_event_replay():
    """Validate HIP marker intervals on short and long running prepared graphs."""
    from contextlib import ExitStack
    from hashlib import sha256
    import json
    from tensor.compiler.hip.working_set import hip_working_set
    from akas.artifacts.read import artifact_path, read_forward, read_program
    from akas.benchmarking.history import Recorder, load_record
    from akas.benchmarking.provenance import digest
    from akas.compilation.tuning import SearchSettings, regional_timing
    from akas.compilation.validate import check_argument
    from akas.execution.plan import ExecutionPlan
    from akas.memory.transfer import write
    from akas.ops.planning import validation
    from akas.optimization.context import dependency_sources
    from tools.lfm2_hip_benchmark import PROFILE
    from tools.model_benchmark import device_for

    settings = SearchSettings(
        hip_events=True, samples=7, repeats=3, cache_working_set_bytes=192 * 1024**2
    )
    bundle = Path("build/hip-pdl-projections/historical-grouped")
    root = Path("build/hip-dispatch-history")
    proof = load_record(root, json.loads(bundle.with_suffix(".json").read_text()))
    assert proof["status"] == "passed" and proof["metadata"]["variant"] == bundle.name
    sha = digest(bundle / "program.json")
    assert sha == proof["metadata"]["program_sha256"]
    meta = dict(
        purpose="diagnostic",
        protocol="hip-stream-events-v1",
        direct_dispatch=os.environ.get("AMD_DIRECT_DISPATCH"),
        provider="hip",
        model=PROFILE.model,
        target=PROFILE.target,
        program_sha256=sha,
        qualification_run_id=proof["id"],
    )
    recorder = Recorder(
        root,
        meta,
        dependency_sources=dependency_sources(),
        change="Verify stream events around conditioned frozen HIP graph replays",
    )
    print("HIP event diagnostic", recorder.id, flush=True)
    rows = []
    try:
        recorder.program(bundle)
        phase = next(
            p for p in read_program(bundle)["phases"] if p["phase"] == "decode"
        )
        data = read_forward(bundle / phase["path"])
        with (
            device_for(PROFILE) as device,
            hip_working_set(
                device,
                settings.cache_working_set_bytes,
                out=recorder.directory / "conditioning",
            ) as (condition, description),
        ):
            meta.update(device=dict(device.info), cache_working_set=description)
            for key, record in data["kernels"].items():
                kind = record["kind"]
                if kind not in ("rms", "ffn"):
                    continue
                binary = artifact_path(bundle, record)
                assert digest(binary) == record["sha256"]
                row = dict(
                    case=dict(batch=1, prompt=0, generated=0, kind=kind, key=key),
                    status="error",
                    samples=[],
                    sha256=record["sha256"],
                )
                rows.append(row)
                with device.load(binary) as kernel, ExitStack() as stack:
                    args = kernel.manifest["arguments"]
                    case = validation(kind, record["parameters"], args)
                    buffers = {}
                    for arg in args:
                        name = arg["name"]
                        buffers[name] = device.from_numpy(case.arguments[name])
                        stack.callback(buffers[name].release)
                    plan = ExecutionPlan(device)
                    plan.bind(kernel, tuple(buffers.values()))
                    plan.submit()
                    for name in case.expected:
                        check_argument(case, name, buffers[name].to_numpy())
                    expected = buffers["out"].to_numpy().tobytes()
                    row["reference_sha256"] = sha256(expected).hexdigest()

                    def reset(buffers=buffers, case=case):
                        write(device, buffers["out"], case.arguments["out"])
                        condition()

                    with plan.capture(resources=(kernel, *buffers.values())) as graph:
                        t = settings.timer()(
                            device,
                            graph.launch,
                            reset=reset,
                            warmup=settings.warmup,
                            samples=settings.samples,
                            repeats=settings.repeats,
                        )
                        row["timing"] = t
                        assert regional_timing(t) == ("gpu_seconds", 1, 7, 3)
                        actual = buffers["out"].to_numpy().tobytes()
                        row["output_sha256"] = sha256(actual).hexdigest()
                        assert actual == expected
                        for name in case.expected:
                            check_argument(case, name, buffers[name].to_numpy())
                    if kind == "ffn" and os.environ["AKAS_HIP_CHECK_EVENTS"] == "clock":
                        row["clock"] = _clock_graph(
                            recorder,
                            plan,
                            (kernel, *buffers.values()),
                            reset,
                            lambda: buffers["out"].to_numpy().tobytes() == expected,
                        )
                    row.update(status="ok", bitwise=True)
            assert len(rows) == 4
    except BaseException as error:
        meta["error"] = repr(error)
        raise
    finally:
        for path in (recorder.directory / "conditioning").glob("*"):
            if path.is_file():
                recorder.artifact(path, "conditioning/" + path.name)
        result = recorder.update(
            dict(schema="akas.benchmark.v1", metadata=meta, results=rows),
            final=True,
            status="failed" if "error" in meta else None,
        )
    assert result["status"] == "passed"


def _retain_isa(binary, recorder, name):
    from tensor.compiler.hip.resources import disassemble_artifact

    assembly = disassemble_artifact(binary)
    path = recorder.directory / f"{name}.s"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(assembly, encoding="utf-8")
    recorder.artifact(path, f"{name}.s")
    return assembly


def _instrument_blocks(forward, phase, out, recorder, stack, indices):
    """Rebind selected calls while preserving all original physical dependencies."""
    from math import prod
    from tensor.compiler.frontend.source import export_source
    from akas.artifacts.read import artifact_path
    from akas.compilation.emit import build_artifact
    from akas.execution.plan import ExecutionPlan

    device = forward.device
    plan = ExecutionPlan(device, forward.plan, labeled=True)
    options = forward._dispatch_options(phase)
    kernels, samples = {}, {}
    for i in indices:
        call = forward.definition.calls[i]
        record = phase["kernels"][call.key]
        sha = record["sha256"]
        if sha not in kernels:
            path = artifact_path(out, record)
            source = recorder.directory / f"traces/trace-{sha}.py"
            source.parent.mkdir(exist_ok=True)
            source.write_text(
                export_source(
                    "tensor.compiler.hip.resources",
                    "trace_blocks",
                    str(path),
                    sha,
                    dependencies=("tensor.compiler.megakernel.pointwise",),
                )
            )
            binary = source.with_suffix(".tbin")
            if not binary.exists():
                build_artifact(source, binary, provider="hip", target=phase["target"])
            recorder.artifact(source, f"traces/{source.name}")
            recorder.artifact(binary, f"traces/{binary.name}")
            isa = _retain_isa(binary, recorder, f"traces/{binary.stem}")
            assert isa.count("s_memrealtime") == 2
            assert "global_load" in isa.split("s_memrealtime")[1]
            kernels[sha] = stack.enter_context(device.load(binary))
        kernel = kernels[sha]
        assert kernel.manifest["launch"] == plan[i][0].manifest["launch"]
        blocks = prod(kernel.manifest["launch"]["grid"])
        ticks = device.zeros(2 * blocks, "uint32")
        stack.callback(ticks.release)
        samples[i] = ticks
        # BoundCall.storage follows the lowered ABI, which can reorder buffers.
        names = call.arguments or tuple(
            call.bindings[arg["name"]] for arg in plan[i][0].manifest["arguments"]
        )
        buffers = [forward.buffers[name] for name in names]
        plan[i] = (kernel, kernel.bind(*buffers, ticks), call.label)
        if options and options["writes"][i] is not None:
            options["writes"][i] = (*options["writes"][i], ticks)
    return plan, options, samples


def _trace_projections(session, phase, out, recorder, prompt, expected):
    """Instrument the first decode projection group, retaining full graph dependencies."""
    from contextlib import ExitStack
    from math import gcd

    import numpy as np

    forward = session.executor.batches.select(1, 1).forward
    calls = forward.definition.calls
    start = next(
        i
        for i, c in enumerate(calls)
        if c.kind == "parallel_linear"
        or (
            c.kind == "linear"
            and len(calls[i : i + 3]) == 3
            and all(
                part.kind == "linear" and part.arguments[0] == c.arguments[0]
                for part in calls[i : i + 3]
            )
        )
    )
    fused = calls[start].kind == "parallel_linear"
    staged = start > 0 and calls[start - 1].kind == "rms_projection_prefix"
    physical = []
    with ExitStack() as stack:
        plan, options, samples = _instrument_blocks(
            forward,
            phase,
            out,
            recorder,
            stack,
            range(start - int(staged), start + (1 if fused else 3)),
        )
        for i in samples:
            call = calls[i]
            record = phase["kernels"][call.key]
            kernel = plan[i][0]
            blocks = kernel.manifest["launch"]["grid"][0]
            if i < start:
                threads = kernel.manifest["launch"]["block"][0]
                per_input = (call.parameters["prefix_words"] + threads - 1) // threads
                assert blocks == 1 + 3 * per_input
                physical.extend([3] + [j for j in (4, 5, 6) for _ in range(per_input)])
            elif fused:
                threads = kernel.manifest["launch"]["block"][0]
                counts = []
                for width, algorithm in zip(
                    call.parameters["widths"],
                    call.parameters["algorithms"],
                    strict=True,
                ):
                    # The traced Q4_0 shapes use 32-lane shuffle reductions
                    # except for the 16-lane packed shared-memory tree.
                    if algorithm == "archived":
                        assert call.parameters["k"] == 2048 and width in (2048, 512)
                    rows = threads // (16 if algorithm == "tree" else 32)
                    counts.append((width + rows - 1) // rows)
                assert sum(counts) == blocks
                cycles = gcd(*counts) if record["schedule"].get("interleave") else 1
                physical += [
                    j for j, n in enumerate(counts) for _ in range(n // cycles)
                ] * cycles
            else:
                physical.extend([i - start] * blocks)
        captured = stack.enter_context(plan.capture(resources=(), **options))
        original = forward.graph
        frames = []
        session.reset()
        output = [int(session.prefill(prompt)[0])]
        forward.graph = captured
        try:
            for _ in range(8):
                output.append(int(session.step([output[-1]])[0]))
                raw = np.concatenate([s.to_numpy() for s in samples.values()]).reshape(
                    -1, 2
                )
                intervals = (
                    raw.astype(np.int64) - int(raw[0, 0]) + 2**31
                ) % 2**32 - 2**31
                assert (intervals[:, 1] > intervals[:, 0]).all()
                # Require actual pairwise intersection of sampled blocks,
                # not merely intersection of the enclosing launch intervals.
                parts = [
                    intervals[np.array(physical) == j] for j in range(max(physical) + 1)
                ]
                overlaps = []
                checks = [(0, 1), (0, 2), (1, 2)]
                if staged:
                    checks.extend((3, j) for j in (4, 5, 6))
                    assert (
                        intervals[np.array(physical) >= 3, 1].max()
                        <= intervals[np.array(physical) < 3, 0].min()
                    )
                for a, b in checks:
                    left, right = parts[a], parts[b]
                    if np.any(
                        (left[:, None, 0] < right[:, 1])
                        & (right[:, 0] < left[:, None, 1])
                    ):
                        overlaps.append([a, b])
                frames.append(
                    dict(
                        origin=int(raw[0, 0]),
                        intervals=intervals.tolist(),
                        overlaps=overlaps,
                    )
                )
        finally:
            forward.graph = original
        assert output == expected[0]
        assert session.read_feature("logits").tobytes() == expected[1].tobytes()
    return dict(first_call=start - int(staged), block_owners=physical, frames=frames)


def _intersecting_blocks(left, right):
    """Count left blocks overlapping any right block, with half-open intervals."""
    import numpy as np

    order = np.argsort(right[:, 0])
    ends = np.maximum.accumulate(right[order, 1])
    prior = np.searchsorted(right[order, 0], left[:, 1], side="left")
    return int(np.count_nonzero((prior > 0) & (ends[prior - 1] > left[:, 0])))


def test_trace_excludes_touching_boundaries_and_gaps():
    import numpy as np

    left = np.array([[0, 1], [1, 3], [6, 9], [12, 14], [20, 30]])
    right = np.array([[10, 12], [1, 6], [2, 3], [15, 21]])
    assert _intersecting_blocks(left, right) == 2
    assert _intersecting_blocks(right, left) == 3


def _trace_ffn_region(session, forward, data, out, recorder, stack, members, verify):
    """Compare three exact outputs, then sample the fused grid in a full replay."""
    from dataclasses import asdict
    from hashlib import sha256
    from math import gcd, prod
    import numpy as np
    from tensor.compiler.frontend.source import export_source
    from tensor.compiler.hip.resources import inspect_artifact
    from tensor.runtime.dependencies import bound_accesses, dependencies
    from akas.artifacts.read import artifact_path
    from akas.benchmarking.provenance import digest
    from akas.compilation.emit import build_artifact
    from akas.execution.plan import ExecutionPlan
    from akas.tensor.executor import submit

    device, original = forward.device, forward.graph
    anchor = members[0]
    indices = range(anchor, members[-1] + 1)
    calls = forward.definition.calls
    writes = forward._dispatch_options(data)["writes"]
    edges = dependencies(
        [bound_accesses(forward.plan[i][1], writes[i]) for i in indices]
    )
    local = [i - anchor for i in members]
    assert all(not edges[i] for i in local) and all(
        writes[i] is not None for i in indices
    )
    inputs = []
    for i in indices:
        record = data["kernels"][calls[i].key]
        inputs.append(
            (str(artifact_path(out, record)), record["sha256"], calls[i].arguments)
        )
    names = [n for i in members for n in calls[i].arguments]
    buffers = [forward.buffers[n] for n in names]
    outputs = [b for i in members for b in writes[i]]
    label = f"ffn-{anchor}"

    def build(suffix, text):
        source = recorder.directory / f"traces/{label}{suffix}.py"
        source.write_text(text)
        binary = source.with_suffix(".tbin")
        build_artifact(source, binary, provider="hip", target=data["target"])
        for path in (source, binary):
            recorder.artifact(path, f"traces/{path.name}")
        isa = _retain_isa(binary, recorder, f"traces/{binary.stem}")
        return binary, stack.enter_context(device.load(binary)), isa

    path, kernel, _ = build(
        "",
        export_source(
            "akas.compilation.regions",
            "horizontal_kernel",
            inputs,
            local,
            dependencies=(
                "tensor.compiler.fusion",
                "tensor.compiler.megakernel.horizontal",
                "tensor.compiler.ir.layout",
            ),
        ),
    )
    launch = kernel.manifest["launch"]
    width = launch["block"][0]
    counts = []
    for i in members:
        part = forward.plan[i][0].manifest["launch"]
        threads = prod(part["grid"]) * prod(part["block"])
        counts.append((threads + width - 1) // width)
    assert sum(counts) == prod(launch["grid"])
    cycles = gcd(*counts)
    owners = np.tile(np.repeat(members, np.array(counts) // cycles), cycles)
    call = kernel.bind(*buffers)
    plan = ExecutionPlan(device, forward.plan, labeled=True)
    for i in reversed(members[1:]):
        del plan[i]
    plan[anchor] = (kernel, call, label)
    result = dict(
        members=members,
        physical_edges=edges,
        launch=launch,
        counts=counts,
        cycles=cycles,
        sha256=digest(path),
        resources=asdict(inspect_artifact(path)),
        active_blocks=device.active_blocks(call),
        samples=[],
    )

    def snapshot(entries, stop):
        hashes = []

        def replay():
            submit(device, entries[:stop])
            hashes.extend(sha256(x.to_numpy().tobytes()).hexdigest() for x in outputs)
            submit(device, entries[stop:])

        forward.graph = SimpleNamespace(launch=replay)
        verify()
        assert len(hashes) == len(outputs) == 3
        return hashes

    try:
        reference = snapshot(forward.plan, members[-1] + 1)
        assert snapshot(plan, anchor + 1) == reference
        result["output_sha256"] = reference
        forward.graph = stack.enter_context(plan.capture(resources=()))
        verify()
        trace, instrumented, isa = build(
            "-ticks",
            export_source(
                "tensor.compiler.hip.resources",
                "trace_blocks",
                str(path),
                digest(path),
                dependencies=("tensor.compiler.megakernel.pointwise",),
            ),
        )
        assert instrumented.manifest["launch"] == launch
        assert (
            isa.count("s_memrealtime") == 2
            and "global_load" in isa.split("s_memrealtime")[1]
        )
        ticks = device.zeros(len(owners) * 2, "uint32")
        stack.callback(ticks.release)
        plan[anchor] = (instrumented, instrumented.bind(*buffers, ticks), label)
        result.update(
            trace_sha256=digest(trace), trace_resources=asdict(inspect_artifact(trace))
        )
        assert snapshot(plan, anchor + 1) == reference
        forward.graph = stack.enter_context(plan.capture(resources=()))
        for replay in range(3):
            verify()
            raw = ticks.to_numpy().reshape(-1, 2)
            origin = int(raw[0, 0])
            intervals = (raw.astype(np.int64) - origin + 2**31) % 2**32 - 2**31
            assert np.all(intervals[:, 1] > intervals[:, 0])
            overlaps = [
                _intersecting_blocks(
                    intervals[owners == i], intervals[owners == anchor]
                )
                for i in members[1:]
            ]
            file = recorder.directory / f"{label}-{replay}.npz"
            np.savez_compressed(file, ticks=raw, owners=owners)
            recorder.artifact(file, file.name)
            result["samples"].append(
                dict(
                    raw=file.name,
                    origin=origin,
                    overlapping_weight_blocks=overlaps,
                    bitwise=True,
                )
            )
            print(label, replay, overlaps, flush=True)
    finally:
        forward.graph = original
    return result


@pytest.mark.skipif(
    os.environ.get("AKAS_HIP_FFN_TRACE") != "1", reason="local HIP trace"
)
def test_prefill_ffn_weight_overlap():
    """Trace real prefill work before the first gate/up computation."""
    from contextlib import ExitStack
    from dataclasses import asdict
    import numpy as np
    from akas.artifacts.read import read_forward, read_program
    from akas.benchmarking.history import Recorder, load_record
    from akas.benchmarking.provenance import digest
    from akas.benchmarking.session import Session
    from akas.optimization.context import dependency_sources
    from tools.lfm2_hip_benchmark import PROFILE
    from tools.model_benchmark import device_for, prompts

    root = Path("build/hip-dispatch-history")
    out = Path("build/hip-pdl-projections/historical-scheduling")
    qualification = load_record(root, "20261231190815338107-e6862b11")
    assert qualification["status"] == "passed"
    assert qualification["metadata"]["program_sha256"] == digest(out / "program.json")
    assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
    prompt = prompts(512, PROFILE.vocab)
    meta = dict(
        purpose="diagnostic",
        protocol="hip-ffn-block-trace-v2",
        graph_environment={
            name: os.environ.get(name)
            for name in (
                "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING",
                "DEBUG_HIP_FORCE_GRAPH_QUEUES",
                "DEBUG_HIP_GRAPH_BATCH_SIZE",
                "GPU_MAX_HW_QUEUES",
            )
        },
        provider="hip",
        target=PROFILE.target,
        model=PROFILE.model,
        checkpoint_sha256=PROFILE.checkpoint_sha256,
        qualification_run_id=qualification["id"],
        prompt=prompt,
    )
    recorder = Recorder(
        root,
        meta,
        dependency_sources=dependency_sources(),
        change="Trace prefill gate/up dequantization against prior work",
    )
    print("FFN diagnostic", recorder.id, flush=True)
    row = dict(case=dict(batch=1, prompt=512, generated=1), status="error", samples=[])
    try:
        recorder.program(out)
        phase = next(
            p
            for p in read_program(out)["phases"]
            if p["phase"] == "prefill" and p["chunk"] == 512
        )
        data = read_forward(out / phase["path"])
        with (
            device_for(PROFILE) as device,
            PROFILE.model_class(
                PROFILE.checkpoint,
                out,
                device,
                checkpoint_options={"tokenizer": False},
                graphs=True,
            ) as model,
            Session(model, batch=1, chunk=512, timeout=120) as session,
            ExitStack() as stack,
        ):
            meta["device"] = dict(device.info)
            session.reset()
            expected = session.prefill(prompt)
            logits = session.read_feature("logits").tobytes()
            forward = model.batches.select(1, 512, phase="prefill").forward
            original = forward.graph

            def verify():
                session.reset()
                assert session.prefill(prompt) == expected
                assert session.read_feature("logits").tobytes() == logits

            calls = forward.definition.calls
            end = next(i for i, c in enumerate(calls) if c.kind == "ffn")
            begin = max(i for i in range(end) if calls[i].kind == "quantize_q16")
            indices = range(begin, end)
            weights = [i for i in indices if calls[i].kind == "dequantize_ggml"]
            assert len(weights) == 2
            meta["calls"] = {
                str(i): dict(
                    kind=calls[i].kind,
                    arguments=calls[i].arguments,
                    sha256=data["kernels"][calls[i].key]["sha256"],
                )
                for i in indices
            }
            meta["plan"] = asdict(original.plan)
            plan, options, samples = _instrument_blocks(
                forward, data, out, recorder, stack, indices
            )
            for width in (1, 2):
                captured = stack.enter_context(
                    plan.capture(resources=(), **(options if width == 2 else {}))
                )
                if width == 2:
                    assert captured.plan == original.plan
                forward.graph = captured
                try:
                    for replay in range(3):
                        verify()
                        raw = {
                            i: t.to_numpy().reshape(-1, 2) for i, t in samples.items()
                        }
                        origin = int(raw[begin][0, 0])
                        intervals = {
                            i: (v.astype(np.int64) - origin + 2**31) % 2**32 - 2**31
                            for i, v in raw.items()
                        }
                        assert all(
                            np.all(v[:, 1] > v[:, 0]) for v in intervals.values()
                        )
                        pairs = {
                            f"{i}:{j}": _intersecting_blocks(intervals[i], intervals[j])
                            for i in weights
                            for j in indices
                            if j not in weights
                        }
                        if width == 1:
                            assert not any(pairs.values())
                        file = recorder.directory / f"blocks-{width}-{replay}.npz"
                        np.savez_compressed(file, **{str(i): v for i, v in raw.items()})
                        recorder.artifact(file, file.name)
                        row["samples"].append(
                            dict(
                                queues=width,
                                replay=replay,
                                origin=origin,
                                raw=file.name,
                                overlapping_weight_blocks=pairs,
                                bitwise=True,
                            )
                        )
                        print(width, replay, pairs, flush=True)
                finally:
                    forward.graph = original
            row["regions"] = []
            for kind in ("rms", "linear"):
                anchor = next(i for i in indices if calls[i].kind == kind)
                region = _trace_ffn_region(
                    session,
                    forward,
                    data,
                    out,
                    recorder,
                    stack,
                    [anchor, *weights],
                    verify,
                )
                row["regions"].append(region)
            if os.environ.get("AKAS_HIP_REQUIRE_OVERLAP") == "1":
                assert all(
                    all(s["overlapping_weight_blocks"])
                    for region in row["regions"]
                    for s in region["samples"]
                )
            row.update(status="ok", output_ids=expected)
    except BaseException as error:
        row["error"] = repr(error)
        raise
    finally:
        record = recorder.update(
            dict(schema="akas.benchmark.v1", metadata=meta, results=[row]), final=True
        )
    assert record["status"] == "passed"


def _teacher_cases(profile):
    """Use the same supplied continuation and output positions in every program."""
    import numpy as np
    from support.oracle import TeacherForcedOracle
    from akas.benchmarking.provenance import digest

    checkpoint = profile.model_class.checkpoint_type(profile.checkpoint)
    oracle = TeacherForcedOracle(checkpoint)
    cases = []
    for dataset in ("src/akas/models/README.md", "src/akas/compilation/README.md"):
        path = Path(dataset)
        ids = checkpoint.tokenizer.encode(path.read_text(encoding="utf-8"))[:95]
        assert len(ids) == 95
        logits = oracle.forward(ids)[31:]
        assert np.isfinite(logits).all()
        cases.append(
            dict(
                dataset=dataset,
                sha256=digest(path),
                ids=ids,
                first_position=31,
                top1=logits.argmax(axis=-1).tolist(),
            )
        )
    return cases


def _teacher_agreement(session, cases):
    import hashlib
    import numpy as np

    datasets = []
    for case in cases:
        session.reset()
        ids = case["ids"]
        top1 = [int(session.prefill([ids[:32]])[0])]
        hashes = hashlib.sha256()
        for token in ids[32:]:
            top1.append(int(session.step([token])[0]))
            logits = session.read_feature("logits")
            assert np.isfinite(logits).all()
            assert int(logits.argmax()) == top1[-1]
            hashes.update(logits.tobytes())
        matches = sum(a == b for a, b in zip(top1, case["top1"], strict=True))
        datasets.append(
            dict(
                dataset=case["dataset"],
                matches=matches,
                tokens=len(top1),
                top1=top1,
                decode_logits_sha256=hashes.hexdigest(),
            )
        )
    return dict(
        datasets=datasets,
        matches=sum(d["matches"] for d in datasets),
        tokens=sum(d["tokens"] for d in datasets),
    )


def _logical_dag(bundle, data, cache):
    """Cross-check registered writes against portable kernels before slot reuse."""
    import tilelang  # noqa: F401
    from tensor.compiler.frontend.portable import export_spec
    from tensor.compiler.fusion import plan
    from tensor.runtime.dependencies import storage_dependencies
    from akas.artifacts.read import artifact_path
    from akas.benchmarking.provenance import digest
    from akas.graph import Call, Graph
    from akas.ops.planning import dispatch_writes, graph_outputs

    graph = Graph.from_metadata(data["forward"])
    inputs, outputs, writes = [], [], []
    for call, declared in zip(graph.calls, dispatch_writes(graph), strict=True):
        record = data["kernels"][call.key]
        sha = record["sha256"]
        if sha not in cache:
            path = artifact_path(bundle, record)
            assert digest(path) == sha
            kernel = export_spec(path)["kernel"]
            names = tuple(kernel.buffer_map[p].name for p in kernel.params)
            io = plan([kernel], [{n: n for n in names}]).region_io(0, 1)
            assert not io.opaque, (call.kind, sha)
            cache[sha] = names, io.live_out
        names, changed = cache[sha]
        binding = call.bindings or dict(zip(names, call.arguments, strict=True))
        assert set(names) == binding.keys()
        actual = {binding[n] for n in changed}
        registered = graph_outputs(call, contract=graph.contract)
        if registered is None and names[-1] == "mapping" and call.bindings:
            # The historical state lift appended a read-only mapping argument
            # to the positional operation and converted its bindings to names.
            assert declared is None and "mapping" not in changed
            original = Call(
                call.kind, call.parameters, tuple(binding[n] for n in names[:-1])
            )
            registered = graph_outputs(original, contract=graph.contract)
        if registered is not None:
            assert actual == set(registered), (call.kind, actual, registered)
        else:
            assert declared is None and graph.phase == "reset" and changed == {"state"}
            assert graph.buffers[binding["state"]].role == "state"
        inputs.append({graph.storage_owner(n) for n in binding.values()})
        outputs.append(
            None if declared is None else {graph.storage_owner(n) for n in actual}
        )
        writes.append(sorted(actual))
    return dict(
        edges=storage_dependencies(inputs, outputs),
        writes=writes,
        fences=[i for i, row in enumerate(outputs) if row is None],
    )


def _bound_ranges(forward):
    """Retain relative device ranges, checking names against every bound ABI."""
    from tensor.runtime.signature import buffer_argument

    base = min(b.pointer for b in forward.buffers.values())
    ranges = {}
    for call, (kernel, bound, _) in zip(
        forward.definition.calls, forward.plan, strict=True
    ):
        assert kernel is forward.kernels[call.key]
        manifest_args = kernel.manifest["arguments"]
        abi = kernel.manifest.get("abi", manifest_args)
        if call.bindings:
            param_to_buffer = dict(call.bindings)
        else:
            param_to_buffer = dict(
                zip(
                    (a["name"] for a in manifest_args),
                    call.arguments,
                    strict=True,
                )
            )
        storage_index = 0
        for abi_item, arg_item in zip(abi, bound.arguments, strict=True):
            if not buffer_argument(abi_item):
                continue
            name = param_to_buffer[abi_item["name"]]
            buf = bound.storage[storage_index]
            storage_index += 1
            desc = arg_item.buffer
            assert arg_item.kind == 1
            assert buf is forward.buffers[name]
            assert desc.address == buf.pointer and desc.byte_size == buf.nbytes
            span = (buf.pointer - base, buf.pointer - base + buf.nbytes)
            assert ranges.setdefault(name, span) == span
        assert storage_index == len(bound.storage)
    return ranges


def test_bound_ranges_check_positional_and_named_arguments():
    from types import SimpleNamespace as NS
    from akas.graph import Call

    x = NS(pointer=4096, nbytes=64)
    y = NS(pointer=4112, nbytes=16)
    kernel = NS(
        manifest=dict(
            arguments=[dict(name="first"), dict(name="last")],
            abi=[dict(name="last"), dict(name="first")],
        )
    )
    calls = [
        Call("copy", {}, ("x", "y")),
        Call("copy", {}, bindings={"last": "x", "first": "y"}),
    ]

    # bound.arguments and bound.storage are ordered by manifest["abi"];
    # positional call.arguments follow manifest["arguments"].
    def bind(in_pass_order, in_abi_order):
        return NS(
            storage=in_abi_order,
            arguments=[
                NS(kind=1, buffer=NS(address=b.pointer, byte_size=b.nbytes))
                for b in in_abi_order
            ],
        )

    second = bind((y, x), (x, y))
    forward = NS(
        definition=NS(calls=calls),
        kernels={calls[0].key: kernel},
        buffers=dict(x=x, y=y),
        plan=[(kernel, bind((x, y), (y, x)), None), (kernel, second, None)],
    )
    assert _bound_ranges(forward) == dict(x=(0, 64), y=(16, 32))
    second.arguments[0].buffer.byte_size += 1
    with pytest.raises(AssertionError):
        _bound_ranges(forward)
    second.arguments[0].buffer.byte_size -= 1
    second.storage = (y, x)
    with pytest.raises(AssertionError):
        _bound_ranges(forward)


def _check_bound_dags(model, bundle, program, recorder):
    """Check both the pre-allocation DAG and actual byte ranges on each capture."""
    import json
    from dataclasses import asdict
    from tensor.runtime.dependencies import bound_accesses, dependencies, queue_plan
    from akas.artifacts.read import read_forward

    cache, counts = {}, []
    for index, phase in enumerate([*program["phases"], program["reset"]]):
        data = read_forward(bundle / phase["path"])
        logical = _logical_dag(bundle, data, cache)
        if phase is program["reset"]:
            forward = model.batches.reset_forward
            assert forward is not None
        else:
            forward = model.batches.select(
                phase["rows"], phase["chunk"], phase=phase["phase"]
            ).forward
        assert json.loads(json.dumps(forward.definition.metadata())) == data["forward"]
        ranges = _bound_ranges(forward)
        options = forward._dispatch_options(data)
        if options:
            plan = forward.graph.plan
            writes = options["writes"]
        else:
            # Ordered capture submits in original call order. Still audit
            # physical storage independently, including reset and state views.
            if phase is program["reset"]:
                assert len(logical["fences"]) == len(forward.plan)
            writes = [
                None
                if i in logical["fences"]
                else tuple(forward.buffers[n] for n in names)
                for i, names in enumerate(logical["writes"])
            ]
            plan = queue_plan(logical["edges"], width=1)
        physical = dependencies(
            [
                bound_accesses(entry[1], changed)
                for entry, changed in zip(forward.plan, writes, strict=True)
            ]
        )
        before = plan.predecessors(logical["edges"])
        assert before == plan.predecessors(physical)
        assert all(
            set(a) <= set(b) for a, b in zip(logical["edges"], physical, strict=True)
        )
        path = recorder.directory / f"dependencies-{index}.json"
        path.write_text(
            json.dumps(
                dict(
                    phase=phase["path"],
                    ranges=ranges,
                    logical=logical,
                    physical=physical,
                    plan=asdict(plan),
                ),
                separators=(",", ":"),
            )
        )
        recorder.artifact(path, path.name)
        counts.append(
            dict(
                phase=phase["path"],
                calls=len(before),
                fences=len(logical["fences"]),
                logical=sum(map(len, logical["edges"])),
                physical=sum(map(len, physical)),
                ordered=sum(m.bit_count() for m in before),
                waits=sum(len(s.waits) for s in plan.submissions) + len(plan.joins),
            )
        )
    return counts


def _check_hip_kernels(device, bundle, program, checks):
    """Recheck the published artifact, including reset and state-only subgraphs."""
    from contextlib import ExitStack
    import json
    from akas.artifacts.read import artifact_path
    from akas.benchmarking.provenance import digest
    from akas.compilation.validate import check_argument, kernel_bindings
    from akas.graph import Graph
    from akas.kernels.definition import definition
    from akas.ops.planning import validation

    assert program["max_requests"] == 1 and not program["rounds"]
    seen = set()
    for phase in [*program["phases"], program["reset"]]:
        assert not phase.get("commit")
        data = json.loads((bundle / phase["path"]).read_text())
        graph = Graph.from_metadata(data["forward"])
        print("Validating", phase["path"], flush=True)
        assert {c.key for c in graph.calls} == set(data["kernels"])
        for key, record in data["kernels"].items():
            binary = artifact_path(bundle, record)
            assert digest(binary) == record["sha256"]
            identity = (key, record["sha256"])
            row = dict(
                phase=phase["path"],
                key=key,
                kind=record["kind"],
                sha256=record["sha256"],
                calls=sum(c.key == key for c in graph.calls),
                status="failed",
            )
            checks.append(row)
            with device.load(binary) as kernel, ExitStack() as stack:
                signature = kernel.manifest["arguments"]
                kernel_bindings(graph, key, signature)
                if identity not in seen:
                    spec = dict(
                        kind=record["kind"],
                        parameters=record["parameters"],
                        contract=graph.contract,
                        phase=graph.phase,
                    )
                    impl, schedule = definition(
                        spec,
                        record["schedule"],
                        dict(provider="hip", target=program["target"]),
                    )
                    parameters = {
                        **dict(impl.defaults),
                        **record["parameters"],
                        **schedule,
                    }
                    call = next(c for c in graph.calls if c.key == key)
                    if (
                        call.bindings.get("mapping")
                        and signature[-1]["name"] == "mapping"
                    ):
                        # Older programs also lifted single-slot row-local state.
                        # The generic input sampler cannot supply a valid slot ID.
                        from akas.validation import mapped_validation

                        states = tuple(
                            i
                            for i, entry in enumerate(signature[:-1])
                            if graph.buffers[call.bindings[entry["name"]]].role
                            == "state"
                        )
                        assert states and phase["rows"] == 1
                        case = mapped_validation(
                            record["kind"], parameters, signature, (states, 1, 1)
                        )
                    else:
                        case = validation(record["kind"], parameters, signature)
                    buffers = {}
                    for entry in signature:
                        name = entry["name"]
                        buffers[name] = device.from_numpy(case.arguments[name])
                        stack.callback(buffers[name].release)
                    kernel.launch(*buffers.values())
                    for name in case.expected:
                        check_argument(case, name, buffers[name].to_numpy())
                    seen.add(identity)
                    del case
                else:
                    row["identical_binary_checked"] = True
                row["status"] = "passed"


def _compile_hip_variant(profile, control, out, variant, device, meta):
    import json
    from tensor.compiler.search import ScheduleProfile
    from akas.artifacts.read import read_program
    from akas.benchmarking.history import load_record
    from akas.benchmarking.provenance import digest
    from akas.compilation import compile_checkpoint
    from akas.compilation.tuning import SearchSettings
    from akas.graph import Graph
    from akas.optimization.incumbents import seed

    phases = [p for p in control["phases"] if p["phase"] in ("decode", "prefill")]
    graphs = [
        (
            p["phase"],
            Graph.from_metadata(
                json.loads((profile.program / p["path"]).read_text())["forward"]
            ),
        )
        for p in phases
    ]
    schedules, meta["incumbents"] = seed(
        "benchmarks",
        graphs,
        provider="hip",
        target=profile.target,
        checkpoint_sha256=profile.checkpoint_sha256,
        hardware=device.info["name"],
    )
    assert schedules is not None
    profiles = None
    originals = {}
    if variant != "ordered":
        ordered = out.parent / "ordered"
        run = load_record(
            "build/hip-dispatch-history",
            json.loads(ordered.with_suffix(".json").read_text()),
        )
        assert run["status"] == "passed"
        assert run["metadata"]["variant"] == "ordered"
        assert run["metadata"]["program_sha256"] == digest(ordered / "program.json")
        assert run["metadata"]["incumbents"] == meta["incumbents"]
        assert run["metadata"]["control_sha256"] == meta["control_sha256"]
        meta["ordered_qualification_run_id"] = run["id"]
        profiles = {}
        for p in read_program(ordered)["phases"]:
            key = (p["phase"], p["rows"], p["chunk"])
            original = json.loads((ordered / p["path"]).read_text())
            originals[key] = original["kernels"]
            profiles[key] = ScheduleProfile(original["tuning"]["profile"])
    policy = dict(control["policy"])
    if variant in ("scheduling", "combined", "staged-combined"):
        policy["dispatch"] = dict(queues=2)
    if variant in ("fusion", "combined", "staged", "staged-combined"):
        policy["linear"] = dict(
            policy["linear"],
            parallel_projections=True,
            projection_prefix_words=1024 if variant.startswith("staged") else 0,
        )
    meta["policy"] = policy
    prior = [
        out.parent / n
        for n in ("ordered", "fusion", "staged")
        if n != variant and (out.parent / n / "program.json").is_file()
    ]
    program = compile_checkpoint(
        profile.model_class,
        profile.checkpoint,
        out,
        checkpoint_options={"tokenizer": False},
        provider="hip",
        target=profile.target,
        geometries=[(p["rows"], p["chunk"]) for p in phases],
        max_requests=control["max_requests"],
        max_context=control["max_context"],
        model_options=control["model_options"],
        policy=policy,
        schedules=schedules,
        rewrite_schedules=profiles,
        device=device,
        latency_history=False,
        reuse_from=prior,
        search_settings=SearchSettings(budget=4, width=2, cover_implementations=True),
    )
    if originals:
        matched = []
        meta["matched_schedules"] = matched
        for p in program["phases"]:
            key = (p["phase"], p["rows"], p["chunk"])
            current = json.loads((out / p["path"]).read_text())["kernels"]
            original = originals[key]
            shared = current.keys() & original.keys()
            changes = [
                k
                for k in sorted(shared)
                if current[k]["schedule"] != original[k]["schedule"]
            ]
            matched.append(
                dict(
                    phase=p["phase"],
                    chunk=p["chunk"],
                    shared=len(shared),
                    changed=changes,
                )
            )
            assert not changes, matched[-1]
            if variant == "scheduling":
                assert current.keys() == original.keys()
            else:
                assert any(
                    k["kind"] in ("parallel_linear", "parallel_q16")
                    for k in current.values()
                )
    return program


def _historical_variant(profile, root, out, variant, device, meta):
    """Change projections or queues while keeping the historical phase portfolio."""
    import json
    from akas.artifacts.read import read_forward, read_program
    from akas.benchmarking.history import load_record
    from akas.benchmarking.provenance import digest
    from akas.compilation.regions import compile_regions
    from akas.compilation.tuning import SearchSettings
    from akas.graph import Graph
    from akas.optimization.coverage import validate_qualification
    from akas.optimization.incumbents import seed

    parent = {
        "historical-combined": "historical-ir-fusion",
        "historical-tiles-prefetch": "historical-tiles",
        "historical-grouped": "historical-tiles-prefetch",
        "historical-wave": "historical-grouped",
        "historical-balanced": "historical-grouped",
        "historical-q4-half": "historical-balanced",
        "historical-packed": "historical-grouped",
        "historical-packed-decode": "historical-grouped",
        "historical-guarded": "historical-grouped",
        "historical-tree": "historical-grouped",
        "historical-overlap": "historical-grouped",
        "historical-overlap-all": "historical-unpack",
        "historical-overlap-mixed": "historical-grouped",
        "historical-overlap-nested": "historical-grouped",
        "historical-overlap-cast": "historical-grouped",
        "historical-overlap-selected": "historical-grouped",
        "historical-overlap-compact": "historical-grouped",
        "historical-rotate": "historical-wave",
        "historical-rotate-expanded": "historical-wave",
        "historical-broadcast": "historical-grouped",
        "historical-positions": "historical-grouped",
        "historical-rotary": "historical-grouped",
        "historical-concurrent-scratch": "historical-grouped",
    }.get(variant, "historical")
    source = (
        profile.program.with_name("program-candidate-final")
        if parent == "historical"
        else out.parent / parent
    )
    evidence = load_record(
        root, json.loads((out.parent / f"{parent}.json").read_text())
    )
    assert evidence["metadata"]["variant"] == parent
    program = read_program(source)
    workload = meta["workload"]
    validate_qualification(
        dict(
            meta,
            program_sha256=digest(source / "program.json"),
            vocab=profile.vocab,
            sampling=dict(output_tokens=workload["output_tokens"]),
        ),
        evidence,
        [(1, n) for n in workload["prefix_tokens"]],
        source,
    )
    meta.update(
        parent_qualification_run_id=evidence["id"],
        native_run_id=evidence["metadata"]["native_run_id"],
        decode_phases=program["decode_phases"],
        prefill_phases=program["prefill_phases"],
        matched_schedules=[],
    )
    originals = [read_forward(source / p["path"]) for p in program["phases"]]
    fusion = variant == "historical-ir-fusion"
    unpack = variant == "historical-unpack"
    guarded = variant == "historical-guarded"
    norm = variant == "historical-tree"
    nested = variant == "historical-overlap-nested"
    selective = variant == "historical-overlap-selected"
    cast = variant == "historical-overlap-cast"
    mixed = nested or cast or variant == "historical-overlap-mixed"
    overlap = (
        selective
        or mixed
        or variant
        in (
            "historical-overlap",
            "historical-overlap-all",
            "historical-overlap-compact",
        )
    )
    wave = variant == "historical-wave" or guarded
    full_packed = variant == "historical-packed-decode"
    packed = full_packed or variant == "historical-packed"
    packed_option = "packed_decode" if full_packed else "packed_ffn"
    balanced = variant == "historical-balanced" or packed
    pipeline = variant == "historical-pipeline-rounded" or wave or balanced
    half = variant == "historical-half-all"
    grouped = variant == "historical-grouped"
    rotate = variant in (
        "historical-rotate",
        "historical-rotate-expanded",
        "historical-broadcast",
        "historical-positions",
    )
    rotary = variant == "historical-rotary"
    tiles = variant == "historical-tiles" or grouped or rotate or rotary
    q4_half = variant == "historical-q4-half"
    prefetch = q4_half or variant in (
        "historical-prefetch",
        "historical-tiles-prefetch",
    )
    replays = None
    if balanced:
        policy, schedules, replays = {}, None, {}
        meta["decode_qualifications"] = {}
        for side, run_id, option in (
            ("short", "20261231235532828781-2c893602", "pipeline_ffn"),
            ("long", "20270101120423595304-c11eadd0", "wave_decode"),
        ):
            if packed and side == "short":
                replays[program["decode_phases"][side]] = packed_option
                continue
            qualified = load_record(root, run_id)
            name = program["decode_phases"][side]
            donor = out.parent / qualified["metadata"]["variant"]
            sha = digest(donor / "program.json")
            validate_qualification(
                dict(
                    meta,
                    program_sha256=sha,
                    vocab=profile.vocab,
                    sampling=dict(output_tokens=workload["output_tokens"]),
                ),
                qualified,
                [(1, n) for n in workload["prefix_tokens"]],
                donor,
            )
            replays[name] = donor, sha, option
            meta["decode_qualifications"][name] = run_id
    elif fusion or unpack or pipeline or half or tiles or prefetch or overlap or norm:
        option = {
            "historical-prefetch": "prefetch_half",
            "historical-tiles-prefetch": "prefetch_half",
            "historical-q4-half": "q4_half",
            "historical-tiles": "specialize_tiles",
            "historical-grouped": "group_tile_loads",
            "historical-wave": "wave_decode",
            "historical-guarded": "pipeline_decode",
            "historical-tree": "wave_tree",
            "historical-overlap": "overlap_blocks",
            "historical-overlap-all": "overlap_blocks",
            "historical-overlap-mixed": "overlap_blocks",
            "historical-overlap-nested": "overlap_blocks",
            "historical-overlap-cast": "overlap_blocks",
            "historical-overlap-selected": "overlap_blocks",
            "historical-overlap-compact": "overlap_blocks",
            "historical-rotate": "pipeline_tiles",
            "historical-rotate-expanded": "pipeline_tiles",
            "historical-broadcast": "pipeline_tiles",
            "historical-positions": "pipeline_tiles",
            "historical-rotary": "fuse_rotary",
            "historical-half-all": "fuse_half_input",
            "historical-unpack": "parallel_unpack",
            "historical-pipeline-rounded": "pipeline_ffn",
            "historical-ir-fusion": "parallel_projections",
        }[variant]
        policy = {
            "normalization" if norm else "attention" if tiles else "linear": {
                option: 8 if overlap else True
            }
        }
        if mixed:
            policy["linear"]["interleave_unpack"] = (
                "cast" if cast else "nested" if nested else True
            )
            policy["linear"]["packed_prefix_words"] = 1024
        if selective or cast or nested or variant == "historical-overlap-compact":
            policy["linear"]["compact_scales"] = True
        schedules, meta["incumbents"] = seed(
            "benchmarks",
            [
                (p["phase"], Graph.from_metadata(d["forward"]))
                for p, d in zip(program["phases"], originals, strict=True)
                if not p.get("state_only")
            ],
            provider="hip",
            target=profile.target,
            checkpoint_sha256=profile.checkpoint_sha256,
            hardware=device.info["name"],
        )
    elif variant == "historical-concurrent-scratch":
        policy = {"dispatch": {"queues": 3, "concurrent_scratch": True}}
        schedules = None
    else:
        policy = {"dispatch": {"queues": 2}}
        schedules = None
    result = compile_regions(
        source,
        out,
        compare_staged=selective,
        decode_pipelines=replays,
        policy=policy,
        device=device,
        schedules=schedules,
        search_settings=SearchSettings(
            decode_positions=tuple(workload["prefix_tokens"])
            if variant == "historical-positions"
            else (),
            hip_events=os.environ.get("AKAS_HIP_EVENT_SEARCH") == "1",
            hip_sequence=packed or norm,
            budget=44
            if rotate
            else 60
            if packed
            else 12
            if norm
            else 24
            if guarded or rotary
            else 16
            if wave
            else 8
            if pipeline or prefetch or grouped or overlap
            else 4,
            width=2,
            cover_implementations=True,
            cache_working_set_bytes=192 * 1024**2
            if pipeline or half or tiles or prefetch or overlap or norm
            else 0,
            samples=7
            if pipeline or half or tiles or prefetch or overlap or norm
            else 3,
        ),
    )
    assert result["parent_program_sha256"] == evidence["metadata"]["program_sha256"]
    for k in ("reset", "decode_phases", "prefill_phases"):
        assert result[k] == program[k]
    meta["policy"] = result["policy"]
    for phase, original in zip(result["phases"], originals, strict=True):
        current = read_forward(out / phase["path"])
        old, new = original["kernels"], current["kernels"]
        shared = old.keys() & new.keys()
        changed = sorted(k for k in shared if old[k] != new[k])
        meta["matched_schedules"].append(
            dict(
                phase=phase["phase"],
                chunk=phase["chunk"],
                shared=len(shared),
                changed=changed,
                added=sorted(new.keys() - shared),
                removed=sorted(old.keys() - shared),
            )
        )
        assert not changed
        if rotary:
            before = Graph.from_metadata(original["forward"])
            after = Graph.from_metadata(current["forward"])
            decisions = current["rotary_partitions"]
            assert len(decisions) == (
                3 if phase["phase"] in ("prefill", "prefill_state") else 2
            )
            count = sum(c.kind == "rms_rope" for c in after.calls)
            assert count + sum(c.kind == "rope" for c in after.calls) == 16
            assert len(before.calls) - len(after.calls) == count
            assert len(before.buffers) - len(after.buffers) == count
            operations = {op["key"]: op for op in current["tuning"]["operations"]}
            for key, decision in decisions.items():
                if key in new:
                    assert decision["launches"] == [[0, 1]]
                    assert decision["fused_us"] < min(
                        decision["ordered_us"], sum(decision["isolated_us"])
                    )
                    op = operations[key]
                else:
                    assert decision["launches"] == [[0], [1]]
                    op = decision["rejected_search"]
                assert op["kind"] == "rms_rope"
                assert {
                    (
                        c["parameters"].get("placement", "ordered"),
                        c["parameters"].get("permute", False),
                        c["parameters"].get("table", False),
                    )
                    for c in op["candidates"]
                } == {
                    (a, b, table)
                    for a in ("ordered", "prefix", "sink", "early")
                    for b in (True, False)
                    for table in (True, False)
                }
                for c in op["candidates"]:
                    if c["status"] == "passed":
                        assert c["bitwise_reference_sha256"] == [
                            old[k]["sha256"] for k in decision["sources"]
                        ]
                        assert c["bitwise_outputs"]["arg2"]["bitwise"]
                        assert len(c["ordered_reference"]["launches"]) == 2
        elif norm:
            before = Graph.from_metadata(original["forward"])
            after = Graph.from_metadata(current["forward"])
            sources = current["pipeline_sources"]
            count = 0
            for a, b in zip(before.calls, after.calls, strict=True):
                if a.kind != "rms" or old[a.key]["schedule"].get("sg"):
                    assert a == b
                    continue
                assert (
                    b.kind == "tree_rms"
                    and b.arguments == a.arguments
                    and sources[b.key] == a.key
                )
                count += 1
            assert count > 0
            for op in current["tuning"]["operations"]:
                if op["kind"] != "tree_rms":
                    continue
                assert len(op["candidates"]) == 10
                assert op["candidates"][0]["parameters"] == op["parameters"]
                assert {
                    (c["parameters"]["tree"], c["parameters"]["row_reads"])
                    for c in op["candidates"][1:]
                } == {
                    (tree, reads)
                    for tree in ("shared", "shuffle", "permute")
                    for reads in ("original", "retain", "prefetch")
                }
                for c in op["candidates"]:
                    assert (
                        c["bitwise_reference_sha256"]
                        == old[sources[op["key"]]]["sha256"]
                    )
                    assert c["bitwise_outputs"]["out"]["bitwise"] == (
                        c["status"] == "passed"
                    )
                print(
                    phase["phase"],
                    op["parameters"],
                    op["selected"]["schedule"],
                    flush=True,
                )
        elif mixed and phase["chunk"] > 1:
            calls = current["forward"]["calls"]
            total = 29 if phase.get("state_only") else 30
            unpack_count = (
                0
                if phase["chunk"] == 32
                else 29
                if phase["phase"].startswith("prefill_long")
                else 27
            )
            assert sum(c["kind"] == "prefix_ffn" for c in calls) == total - unpack_count
            assert current["horizontal_sources"].keys() == new.keys() - shared
            for op in current["tuning"]["operations"]:
                if op["kind"] not in ("prefix_prepare", "prefix_ffn"):
                    continue
                pos = int(op["kind"] == "prefix_ffn")
                original_key = current["horizontal_sources"][op["key"]][pos]
                for c in op["candidates"]:
                    assert c["bitwise_reference_sha256"] == old[original_key]["sha256"]
                    assert len(c["bitwise_outputs"]) == (1 if pos else 3)
                    assert all(v["bitwise"] for v in c["bitwise_outputs"].values()) == (
                        c["status"] == "passed"
                    )
            if phase["chunk"] == 32:
                assert len(calls) == len(original["forward"]["calls"])
                continue
            (key,) = current["region_partitions"]
            decision = current["region_partitions"][key]
            assert decision["launches"] in ([[0, 1, 2]], [[0], [1], [2]])
            fused = decision["launches"] == [[0, 1, 2]]
            assert (key in new) == fused
            kind = "cast_unpack" if cast else "interleaved_unpack"
            count = sum(c["kind"] == kind for c in current["forward"]["calls"])
            assert count == (unpack_count if fused else 0)
            assert (
                len(original["forward"]["calls"])
                == len(current["forward"]["calls"]) + 2 * count
            )
            keys = current["horizontal_sources"][key] if fused else decision["sources"]
            indices = (0, 1, 2) if cast else (0, 3, 4)
            assert tuple(decision["source_indices"]) == indices
            refs = [old[keys[n]]["sha256"] for n in indices]
            op = (
                next(o for o in current["tuning"]["operations"] if o["key"] == key)
                if fused
                else decision["rejected_search"]
            )
            if fused:
                assert decision["fused_us"] < min(
                    decision["ordered_us"], sum(decision["isolated_us"])
                )
            else:
                assert all(k in shared for k in keys)
                assert op["key"] == key and decision["rejected_kernel"]["kind"] == kind
                assert all(
                    a == b
                    for a, b in zip(original["forward"]["calls"], calls, strict=True)
                    if b["kind"] not in ("prefix_prepare", "prefix_ffn")
                )
            assert {
                c["parameters"].get("cycles", "full") for c in op["candidates"]
            } == {"full", 2, 4, 8, 16}
            assert {
                c["parameters"].get("tail_cycles", 1) for c in op["candidates"]
            } == ({1, 7, 21, 168} if nested else {1})
            for c in op["candidates"]:
                assert c["bitwise_reference_sha256"] == refs
                assert c["bitwise_outputs"].keys() == (
                    {"arg1", "arg3", "arg5"} if cast else {"arg4", "arg6", "arg8"}
                )
                assert all(v["bitwise"] for v in c["bitwise_outputs"].values()) == (
                    c["status"] == "passed"
                )
            print(
                phase["phase"],
                phase["chunk"],
                "unpack",
                "fused" if fused else "ordered",
                op["selected"]["schedule"],
                flush=True,
            )
        elif overlap:
            from collections import Counter

            if phase["chunk"] != 1:
                assert current == original
                if variant == "historical-overlap-all" and phase["chunk"] >= 128:
                    count = sum(
                        c["kind"] == "parallel_unpack"
                        for c in current["forward"]["calls"]
                    )
                    assert count == (
                        29 if phase["phase"].startswith("prefill_long") else 27
                    )
                continue
            sources = dict(current["overlap_sources"])
            evaluations = [
                o for o in current["tuning"]["operations"] if o["key"] not in shared
            ]
            counts = Counter(
                overlap_rms=60, overlap_linear=30, overlap_ffn=30, overlap_linear_add=30
            )
            if selective:
                before = Graph.from_metadata(original["forward"])
                after = Graph.from_metadata(current["forward"])
                rows = current["staged_partitions"]
                assert sorted(len(row["positions"]) for row in rows.values()) == [
                    8,
                    22,
                    30,
                ]
                modified = set()
                for row in rows.values():
                    trials = [row, *row["alternatives"]]
                    assert sorted(r["blocks"] for r in trials) == [1, 2, 4, 8]
                    for other in row["alternatives"]:
                        assert set(other["keys"]).isdisjoint(new)
                        assert other["positions"] == row["positions"]
                        evaluations.extend(other["rejected_search"])
                        sources.update(dict.fromkeys(other["keys"], other["sources"]))
                    assert len(row["timings"]) == 2
                    assert (
                        row["working_set"]
                        == current["tuning"]["region_context"]["cache_working_set"]
                    )
                    keep = row["decision"] == "staged"
                    for i in row["positions"]:
                        end = i + len(row["keys"])
                        assert [c.key for c in before.calls[i:end]] == row["sources"]
                        if keep:
                            modified.update(range(i, end))
                            assert [c.key for c in after.calls[i:end]] == row["keys"]
                        else:
                            counts.subtract(
                                "overlap_" + c.kind for c in before.calls[i:end]
                            )
                    if keep:
                        assert all(
                            t["staged"]["median_seconds"]
                            < t["ordered"]["median_seconds"]
                            for t in row["timings"]
                        )
                    else:
                        assert set(row["keys"]).isdisjoint(new)
                        evaluations.extend(row["rejected_search"])
                        sources.update(dict.fromkeys(row["keys"], row["sources"]))
                    print(
                        phase["phase"],
                        len(row["positions"]),
                        row["decision"],
                        row["blocks"] if keep else 0,
                        flush=True,
                    )
                assert all(
                    a == b
                    for j, (a, b) in enumerate(
                        zip(before.calls, after.calls, strict=True)
                    )
                    if j not in modified
                )
            assert len(sources) == len(evaluations) == (28 if selective else 7)
            assert current["overlap_sources"].keys() == new.keys() - shared
            assert len(current["forward"]["calls"]) == len(original["forward"]["calls"])
            assert (
                Counter(
                    c["kind"]
                    for c in current["forward"]["calls"]
                    if c["kind"].startswith("overlap_")
                )
                == counts
            )
            for op in evaluations:
                kind = op["kind"]
                group = sources[op["key"]]
                position = {
                    "overlap_rms": 0,
                    "overlap_ffn": 1,
                    "overlap_linear": 1,
                    "overlap_linear_add": 2,
                }[kind]
                expected = old[group[position]]["sha256"]
                assert {
                    c["parameters"].get("native_align", False) for c in op["candidates"]
                } == ({False} if kind == "overlap_rms" else {True, False})
                if kind != "overlap_rms":
                    assert {
                        (
                            c["parameters"].get("native_align", False),
                            c["parameters"].get("specialize", False),
                        )
                        for c in op["candidates"]
                    } == {(x, y) for x in (True, False) for y in (True, False)}
                for c in op["candidates"]:
                    assert c["bitwise_reference_sha256"] == expected
                    outputs = c["bitwise_outputs"]
                    assert sum(v["source"] == "original" for v in outputs.values()) == 1
                    assert all(v["bitwise"] for v in outputs.values()) == (
                        c["status"] == "passed"
                    )
                print(phase["phase"], kind, op["selected"]["schedule"], flush=True)
        elif pipeline:
            if phase["chunk"] != 1:
                assert current == original
                continue
            short_packed = (
                packed and phase["phase"] == program["decode_phases"]["short"]
            )
            if short_packed:
                wave = False
                assert phase["policy"]["linear"][packed_option] is True
                assert "pipeline_origin" not in phase
                assert current["allocations"] == original["allocations"]
                assert all(
                    a == b
                    or (
                        (a.kind, b.kind)
                        in (
                            ("ffn", "packed_ffn"),
                            ("linear", "packed_linear"),
                            ("linear_add", "packed_linear_add"),
                            ("linear", "packed_vector"),
                        )
                        and a.parameters.items() <= b.parameters.items()
                        and a.arguments == b.arguments
                    )
                    for a, b in zip(
                        Graph.from_metadata(original["forward"]).calls,
                        Graph.from_metadata(current["forward"]).calls,
                        strict=True,
                    )
                )
            elif balanced:
                donor, identity, option = replays[phase["phase"]]
                wave = option == "wave_decode"
                (prior,) = [
                    p
                    for p in read_program(donor)["phases"]
                    if p["phase"] == phase["phase"]
                ]
                origin = read_forward(donor / prior["path"])
                assert phase["pipeline_origin"] == dict(
                    program_sha256=identity, phase_sha256=prior["sha256"], option=option
                )
                assert phase["policy"]["linear"][option] is True
                assert (
                    current["tuning"]["region_search"]
                    == origin["tuning"]["region_search"]
                )
                assert all(new[k] == origin["kernels"][k] for k in new.keys() - shared)
                if wave:
                    assert current["forward"] == origin["forward"]
                else:
                    assert all(
                        a == b
                        or (
                            a.kind == "ffn"
                            and b.kind == "pipeline_ffn"
                            and a.arguments == b.arguments
                        )
                        for a, b in zip(
                            Graph.from_metadata(original["forward"]).calls,
                            Graph.from_metadata(current["forward"]).calls,
                            strict=True,
                        )
                    )
            inherited = original.get("pipeline_sources", {})
            assert inherited.items() <= current["pipeline_sources"].items()
            assert (
                current["pipeline_sources"].keys() - inherited.keys()
                == new.keys() - shared
            )
            cache = current["tuning"]["region_context"]["cache_working_set"]
            assert cache["method"] == "independent-hip-stream-v1"
            assert cache["weight_bytes"] == 192 * 1024**2
            ffn = "wave_ffn" if wave and phase["phase"] == "decode" else "pipeline_ffn"
            if short_packed:
                ffn = "packed_ffn"
            if guarded and phase["phase"] == "decode_long":
                ffn = "tree_ffn"
            counts = {ffn: 30}
            if guarded:
                counts.update(pipeline_linear=46, pipeline_linear_add=60)
            elif wave:
                counts.update(wave_linear=46, wave_linear_add=60)
            elif short_packed and full_packed:
                counts.update(packed_linear=46, packed_linear_add=60, packed_vector=1)
            assert {new[k]["kind"] for k in new.keys() - shared} == counts.keys()
            assert len(new.keys() - shared) == (
                6 if wave else 7 if short_packed and full_packed else 1
            )
            for kind, count in counts.items():
                assert (
                    sum(c["kind"] == kind for c in current["forward"]["calls"]) == count
                )
            for operation in current["tuning"]["operations"]:
                if operation["key"] in shared:
                    continue
                kind = operation["kind"]
                stages = range(1, 5) if kind == ffn or guarded else (1,)
                permutations = (
                    (False, True)
                    if kind.startswith(("wave_", "pipeline_linear"))
                    else (False,)
                )
                trees = (
                    ("shared", "shuffle", "permute")
                    if kind == "tree_ffn"
                    else ("shared",)
                )
                if kind.startswith("packed_"):
                    default = "native" if kind == "packed_ffn" else "portable"
                    modes = (
                        ("portable", "native", "loads")
                        if kind == "packed_vector"
                        else (
                            "portable",
                            "native",
                            "fields",
                            "native-fields",
                            "loads",
                            "both",
                        )
                    )
                    widths = (
                        (0, 64, 256)
                        if kind in ("packed_ffn", "packed_vector")
                        else (0, 64, 128)
                    )
                    assert len(operation["candidates"]) == 1 + 10 * len(modes)
                    base = "linear.hip." + kind
                    assert set(operation["eligible_implementations"]) == {
                        base,
                        base + ":coarsened",
                    }
                    for c in operation["candidates"]:
                        spec = c["parameters"]
                        coarsened = "coarsen_blocks" in spec
                        assert c["identifier"] == (
                            base + ":coarsened" if coarsened else base
                        )
                        assert not (coarsened and "regroup_threads" in spec)
                    assert (
                        operation["candidates"][0]["parameters"]
                        == operation["parameters"]
                    )
                    assert {
                        (
                            c["parameters"].get("packed_mode", default),
                            c["parameters"].get("permute", False),
                            c["parameters"].get("regroup_threads", 0),
                            c["parameters"].get("coarsen_blocks", 1),
                        )
                        for c in operation["candidates"]
                    } == {
                        (mode, shuffle, width, blocks)
                        for mode in modes
                        for shuffle in (True, False)
                        for width, blocks in (
                            [(t, 1) for t in widths] + [(0, 2), (0, 4)]
                        )
                    }
                else:
                    assert {
                        (
                            p.get("load_stages", 1),
                            p.get("native_align", False),
                            p.get("permute", False),
                            p.get("tree", "shared"),
                        )
                        for p in (c["parameters"] for c in operation["candidates"])
                    } == {
                        (n, a, b, tree)
                        for n in stages
                        for a in (False, True)
                        for b in permutations
                        for tree in trees
                    }
                for c in operation["candidates"]:
                    assert (
                        c["bitwise_reference_sha256"]
                        == old[current["pipeline_sources"][operation["key"]]]["sha256"]
                    )
                    assert c["bitwise_outputs"]["out"]["bitwise"] == (
                        c["status"] == "passed"
                    )
                    if c["status"] != "passed":
                        assert c["reason"] == "bitwise output mismatch for out"
                print(
                    phase["phase"],
                    kind,
                    operation["selected"]["schedule"],
                    "rejected",
                    sum(c["status"] != "passed" for c in operation["candidates"]),
                    flush=True,
                )
        elif q4_half:
            if phase["phase"] not in ("prefill", "prefill_state"):
                assert current == original
                continue
            assert current["allocations"] == original["allocations"]
            before, after = (
                Graph.from_metadata(d["forward"]) for d in (original, current)
            )
            assert before.buffers == after.buffers
            changed_sites = 0
            for a, b in zip(before.calls, after.calls, strict=True):
                if a == b:
                    continue
                assert a.kind in ("linear", "ffn") and b.kind == "q4_half_" + a.kind
                assert (
                    a.arguments == b.arguments
                    and a.parameters.items() <= b.parameters.items()
                )
                assert current["pipeline_sources"][b.key] == a.key
                changed_sites += 1
            assert changed_sites == (51 if phase["chunk"] == 32 else 4)
            assert len(new.keys() - shared) == (4 if phase["chunk"] == 32 else 2)
            for op in current["tuning"]["operations"]:
                if op["key"] in shared:
                    continue
                source_key = current["pipeline_sources"][op["key"]]
                rows = op["candidates"]
                assert len(rows) == 9 and rows[0]["parameters"] == op["parameters"]
                assert {
                    (
                        c["parameters"]["half_k"],
                        c["parameters"]["half_pad"],
                        c["parameters"]["packed_fma"],
                    )
                    for c in rows[1:]
                } == {
                    (k, p, f) for k in (16, 32) for p in (0, 1) for f in (True, False)
                }
                for c in rows:
                    assert c["bitwise_reference_sha256"] == old[source_key]["sha256"]
                    assert c["bitwise_outputs"]["out"]["bitwise"] == (
                        c["status"] == "passed"
                    )
                print(
                    phase["phase"],
                    phase["chunk"],
                    op["kind"],
                    op["parameters"]["r"],
                    op["selected"]["schedule"],
                    flush=True,
                )
        elif prefetch:
            if phase["chunk"] < 128:
                assert current == original
                continue
            inherited = original.get("pipeline_sources", {})
            assert inherited.items() <= current["pipeline_sources"].items()
            assert (
                current["pipeline_sources"].keys() - inherited.keys()
                == new.keys() - shared
            )
            assert {new[k]["kind"] for k in new.keys() - shared} == {
                "prefetch_linear",
                "prefetch_ffn",
            }
            assert sum(
                c["kind"].startswith("prefetch_") for c in current["forward"]["calls"]
            ) == (51 if phase["phase"].startswith("prefill_long") else 47)
            for operation in current["tuning"]["operations"]:
                if operation["key"] in shared:
                    continue
                candidates = operation["candidates"]
                assert {
                    (
                        c["parameters"].get("prefetch", False),
                        c["parameters"].get("packed_fma", False),
                    )
                    for c in candidates
                } == {(a, b) for a in (True, False) for b in (True, False)}
                for c in candidates:
                    assert (
                        c["bitwise_reference_sha256"]
                        == old[current["pipeline_sources"][operation["key"]]]["sha256"]
                    )
                    assert c["bitwise_outputs"]["out"]["bitwise"] == (
                        c["status"] == "passed"
                    )
                print(
                    phase["phase"],
                    phase["chunk"],
                    operation["kind"],
                    operation["selected"]["schedule"],
                    flush=True,
                )
        elif tiles:
            if not phase["phase"].startswith(("decode", "prefill_long")):
                assert current == original
                continue
            decode = phase["chunk"] == 1
            kind = ("pipelined_" if rotate else "grouped_" if grouped else "tile_") + (
                "attention_partial" if decode else "window_attention"
            )
            inherited = original.get("pipeline_sources", {})
            assert inherited.items() <= current["pipeline_sources"].items()
            assert (
                current["pipeline_sources"].keys() - inherited.keys()
                == new.keys() - shared
            )
            assert len(current["forward"]["calls"]) == len(original["forward"]["calls"])
            assert sum(c["kind"] == kind for c in current["forward"]["calls"]) == 8
            (operation,) = [
                o for o in current["tuning"]["operations"] if o["kind"] == kind
            ]
            if rotate:
                source = old[current["pipeline_sources"][operation["key"]]]
                assert new[operation["key"]]["parameters"] == dict(
                    source["parameters"],
                    copy_elements=source["schedule"].get("copy_elements", 1),
                )
                modes = {"original", "scalar", "unrolled", "double", "triple"}
                modes.update(
                    (
                        "broadcast",
                        "readlane",
                        "keys-4+readlane",
                        "kv-2+readlane",
                        "kv-4+readlane",
                    )
                )
                if decode:
                    modes.update(("stagger-raw", "readlane+stagger-raw"))
                modes.update(
                    (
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
                    )
                )
                assert {
                    (
                        c["parameters"].get("tile_pipeline", "original"),
                        c["parameters"].get("permute", False),
                    )
                    for c in operation["candidates"]
                } == {(mode, flag) for mode in modes for flag in (False, True)}
            elif grouped:
                assert {
                    c["parameters"].get("copy_elements", 1)
                    for c in operation["candidates"]
                } == ({1, 2, 4} if decode else {1, 2, 4, 8})
            else:
                modes = {"masked", "full", "bounded"} if decode else {"masked", "full"}
                assert {
                    c["parameters"].get("tile_loads", "masked")
                    for c in operation["candidates"]
                } == modes
            for c in operation["candidates"]:
                assert (
                    c["bitwise_reference_sha256"]
                    == old[current["pipeline_sources"][operation["key"]]]["sha256"]
                )
                assert c["bitwise_outputs"]["out"]["bitwise"] == (
                    c["status"] == "passed"
                )
            print(phase["phase"], kind, operation["selected"]["schedule"], flush=True)
        elif half:
            if phase["chunk"] == 1:
                assert current == original
                continue
            before = Graph.from_metadata(original["forward"])
            after = Graph.from_metadata(current["forward"])
            removed = {
                c.arguments[0] for c in before.calls if c.kind == "linear_half_input"
            }
            assert len(removed) == 51
            assert after.buffers.keys() == before.buffers.keys() - removed
            assert all(removed.isdisjoint(group) for group in current["allocations"])
            assert all(before.buffers[n].dtype == "float32" for n in removed)
            meta["matched_schedules"][-1]["eliminated_intermediate_bytes"] = sum(
                8 * before.buffers[n].shape[0] for n in removed
            )
            assert current["epilogue_sources"].keys() == new.keys() - shared
            assert {new[k]["kind"] for k in new.keys() - shared} == {"rms_half_input"}
            assert (
                len(original["forward"]["calls"])
                == len(current["forward"]["calls"]) + 51
            )
            assert (
                sum(c["kind"] == "rms_half_input" for c in current["forward"]["calls"])
                == 51
            )
            for op in current["tuning"]["operations"]:
                if op["kind"] != "rms_half_input":
                    continue
                refs = [
                    old[k]["sha256"] for k in current["epilogue_sources"][op["key"]]
                ]
                assert {
                    c["parameters"].get("unroll_epilogue", False)
                    for c in op["candidates"]
                } == {False, True}
                for c in op["candidates"]:
                    assert c["bitwise_reference_sha256"] == refs
                    assert c["bitwise_outputs"]["out"]["bitwise"] == (
                        c["status"] == "passed"
                    )
                print(
                    phase["phase"],
                    op["parameters"],
                    op["selected"]["schedule"],
                    flush=True,
                )
        elif unpack:
            if phase["chunk"] < 128:
                assert current == original
                continue
            assert current["horizontal_sources"].keys() == new.keys() - shared
            assert {new[k]["kind"] for k in new.keys() - shared} == {"parallel_unpack"}
            count = sum(
                c["kind"] == "parallel_unpack" for c in current["forward"]["calls"]
            )
            assert count == (29 if phase["phase"].startswith("prefill_long") else 27)
            assert (
                len(original["forward"]["calls"])
                == len(current["forward"]["calls"]) + 2 * count
            )
        elif fusion:
            assert new.keys() - shared
            assert current["horizontal_sources"].keys() == new.keys() - shared
            if phase["phase"].startswith("decode"):
                assert all(
                    new[k]["parameters"]["algorithms"] == ["shuffle"] * 3
                    for k in new.keys() - shared
                )
            assert all(
                new[k]["kind"] in ("parallel_linear", "parallel_q16")
                for k in new.keys() - shared
            )
        elif variant == "historical-concurrent-scratch":
            from akas.compilation.buffers import scratch_slots

            graph = Graph.from_metadata(original["forward"])
            slots = scratch_slots(graph, queues=3)
            assert current == dict(
                original, dispatch=dict(version=1, queues=3), allocations=slots
            )
            if phase["phase"].startswith("decode"):
                assert len(slots) == len(original["allocations"]) + 1
        else:
            assert current == dict(original, dispatch=dict(version=1, queues=2))
    return result


@pytest.mark.skipif(
    not os.environ.get("AKAS_HIP_QUALIFY"), reason="full HIP qualification"
)
def test_lfm2_hip_program_qualification():
    """Untimed checks only. Use tools.baselines for all stream measurements."""
    import json
    import numpy as np
    from akas.artifacts.read import read_program
    from akas.benchmarking.history import Recorder, load_record
    from akas.benchmarking.provenance import digest, write
    from akas.benchmarking.session import Session
    from akas.benchmarking.workload import load, prompt_digest, synthetic_prompts
    from akas.optimization.context import dependency_sources
    from akas.optimization.coverage import check_program
    from akas.optimization.evaluation import diagnostic
    from tools.lfm2_hip_benchmark import PROFILE
    from tools.model_benchmark import device_for

    variant = os.environ["AKAS_HIP_QUALIFY"]
    assert variant in (
        "retained",
        "historical",
        "historical-ir-fusion",
        "historical-unpack",
        "historical-pipeline-rounded",
        "historical-half-all",
        "historical-tiles",
        "historical-prefetch",
        "historical-tiles-prefetch",
        "historical-grouped",
        "historical-wave",
        "historical-balanced",
        "historical-q4-half",
        "historical-packed",
        "historical-packed-decode",
        "historical-guarded",
        "historical-tree",
        "historical-overlap",
        "historical-overlap-all",
        "historical-overlap-mixed",
        "historical-overlap-nested",
        "historical-overlap-cast",
        "historical-overlap-selected",
        "historical-overlap-compact",
        "historical-rotate",
        "historical-rotate-expanded",
        "historical-broadcast",
        "historical-positions",
        "historical-rotary",
        "historical-concurrent-scratch",
        "historical-scheduling",
        "historical-combined",
        "ordered",
        "fusion",
        "scheduling",
        "combined",
        "staged",
        "staged-combined",
    )
    assert os.environ.get("AKAS_SKIP_AUTOTUNE") != "1"
    assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
    root = Path("build/hip-dispatch-history")
    work = Path("build/hip-pdl-projections")
    out = PROFILE.program if variant == "retained" else work / variant
    if variant == "historical":
        out = PROFILE.program.with_name("program-candidate-final")
    matched = variant.startswith("historical-")
    control_path = (
        PROFILE.program.with_name("program-candidate-final")
        if matched
        else PROFILE.program
    )
    control = read_program(control_path)
    workload = load("single-user-long-context-v1")
    meta = dict(
        purpose="model-qualification",
        runtime="akas",
        provider="hip",
        target=PROFILE.target,
        protocol="hip-program-qualification-v1",
        model=PROFILE.model,
        checkpoint_sha256=PROFILE.checkpoint_sha256,
        variant=variant,
        workload=workload,
        control_sha256=digest(control_path / "program.json"),
        checks=[],
    )
    recorder = Recorder(
        root,
        meta,
        dependency_sources=dependency_sources(),
        change=f"Qualify {variant} HIP graph on the canonical long-context workload",
    )
    print("Qualification", recorder.id, variant, flush=True)
    report = dict(schema="akas.benchmark.v1", metadata=meta, results=[])
    passed = False
    try:
        reference = None
        if variant != "retained":
            reference_file = (
                work / "historical.json"
                if matched
                else Path("build/hip-pdl/retained.json")
            )
            reference_id = json.loads(reference_file.read_text())
            previous = load_record(root, reference_id)
            assert previous["status"] == "passed" and previous["metadata"][
                "variant"
            ] == ("historical" if matched else "retained")
            if matched:
                assert reference_id == "20261231161458962967-6db0cd58"
            assert previous["metadata"]["program_sha256"] == meta["control_sha256"]
            assert previous["metadata"]["workload"] == workload
            assert (
                previous["metadata"]["checkpoint_sha256"] == PROFILE.checkpoint_sha256
            )
            meta["reference_run_id"] = reference_id
            reference = root / "runs" / reference_id / "diagnostics.npz"
            assert digest(reference) == next(
                a["sha256"]
                for a in previous["artifacts"]
                if a["path"] == "diagnostics.npz"
            )
        with device_for(PROFILE) as device:
            meta["device"] = dict(device.info)
            if variant == "historical":
                historical = load_record("benchmarks", "20261219185403770189-dc034df6")
                origin = historical["metadata"]
                assert historical["status"] == "passed"
                assert origin["protocol"] == "native-token-step-v2"
                for key in ("model", "provider", "target", "checkpoint_sha256"):
                    assert origin[key] == meta[key]
                assert origin["device"]["name"] == device.info["name"]
                assert {s["program_sha256"] for s in historical["search"]} == {
                    digest(out / "program.json")
                }
                program = read_program(out)
                meta.update(
                    native_run_id=historical["id"],
                    native_protocol=origin["protocol"],
                    decode_phases=program["decode_phases"],
                    prefill_phases=program["prefill_phases"],
                )
            elif variant.startswith("historical-"):
                program = _historical_variant(PROFILE, root, out, variant, device, meta)
            elif variant == "retained":
                program = control
            else:
                program = _compile_hip_variant(
                    PROFILE, control, out, variant, device, meta
                )
            recorder.program(out)
            meta["program_sha256"] = digest(out / "program.json")
            meta["coverage_gaps"] = check_program(out)
            assert not meta["coverage_gaps"]
            meta["phases"] = []
            for phase in program["phases"]:
                data = json.loads((out / phase["path"]).read_text())
                calls = data["forward"]["calls"]
                meta["phases"].append(
                    dict(
                        phase=phase["phase"],
                        chunk=phase["chunk"],
                        calls=len(calls),
                        grouped=sum(
                            c["kind"]
                            in (
                                "parallel_linear",
                                "parallel_q16",
                                "parallel_unpack",
                                "interleaved_unpack",
                                "cast_unpack",
                                "rms_half_input",
                            )
                            for c in calls
                        ),
                        staged_prefill=sum(c["kind"] == "prefix_ffn" for c in calls),
                        staged_decode=sum(
                            c["kind"] in ("overlap_rms", "overlap_ffn") for c in calls
                        ),
                        queues=data.get("dispatch", {}).get("queues", 1),
                    )
                )
            _check_hip_kernels(device, out, program, meta["checks"])
            cases = _teacher_cases(PROFILE)
            meta.update(
                teacher_cases=cases, oracle="NumPy FP64, GGUF host dequantization"
            )
            if reference:
                assert cases == previous["metadata"]["teacher_cases"]
            values = {}
            with PROFILE.model_class(
                PROFILE.checkpoint,
                out,
                device,
                checkpoint_options={"tokenizer": False},
                graphs=True,
            ) as model:
                with Session(model, batch=1, chunk=32, timeout=1800) as session:
                    agreement = _teacher_agreement(session, cases)
                    meta["teacher_forced"] = agreement
                    print(
                        "FP64 agreement",
                        agreement["matches"],
                        agreement["tokens"],
                        flush=True,
                    )
                    assert agreement["matches"] / agreement["tokens"] >= 0.90
                for prefix in workload["prefix_tokens"]:
                    key = f"b1-p{prefix}"
                    row = dict(
                        case=dict(batch=1, prompt=prefix, generated=3),
                        status="error",
                        samples=[],
                        prompt_sha256=prompt_digest(
                            synthetic_prompts(PROFILE.vocab, 1, prefix)
                        ),
                    )
                    report["results"].append(row)
                    feature = diagnostic(
                        model, dict(chunk=PROFILE.chunk), 1, prefix, timeout=2700
                    )
                    assert feature.size and np.isfinite(feature).all()
                    values[key] = feature
                    if reference:
                        with np.load(reference, allow_pickle=False) as saved:
                            expected = saved[key]
                        assert expected.shape == feature.shape
                        relative = float(
                            np.linalg.norm(feature.astype("float64") - expected)
                        ) / max(
                            1e-30, float(np.linalg.norm(expected.astype("float64")))
                        )
                        row.update(
                            relative_error=relative,
                            bitwise=feature.tobytes() == expected.tobytes(),
                        )
                        assert relative <= 0.01
                        if matched:
                            # Every historical derivative preserves the qualified
                            # HIP model's outputs bit for bit, whatever its variant name.
                            assert row["bitwise"]
                    row["status"] = "ok"
                    print(key, row.get("relative_error"), flush=True)
                    recorder.update(report)
                meta["bitwise_program"] = len(report["results"]) == len(
                    workload["prefix_tokens"]
                ) and all(row.get("bitwise") is True for row in report["results"])
                meta["dependencies"] = _check_bound_dags(model, out, program, recorder)
            path = recorder.directory / "diagnostics.npz"
            np.savez(path, **values)
            recorder.artifact(path, path.name)
            assert meta["program_sha256"] == digest(out / "program.json")
            assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
            passed = True
    except BaseException as error:
        meta["error"] = repr(error)
        raise
    finally:
        result = recorder.update(
            report, final=True, status="passed" if passed else "failed"
        )
    assert result["status"] == "passed"
    destination = Path("build/hip-pdl") if variant == "retained" else work
    write(destination / f"{variant}.json", recorder.id)


@pytest.mark.skipif(
    os.environ.get("AKAS_HIP_FUSION") != "1", reason="local HIP compiler and checkpoint"
)
def test_lfm2_compiled_projection_replay():
    """Compare six HIP plans, including a compiler-generated consumer prologue."""
    import json
    import numpy as np
    import tensor

    from akas.artifacts.read import read_program
    from akas.benchmarking.history import Recorder
    from akas.benchmarking.provenance import digest
    from akas.benchmarking.session import Session
    from akas.compilation import compile_checkpoint
    from akas.compilation.tuning import SearchSettings
    from akas.graph import Graph
    from akas.optimization.incumbents import seed
    from tools.lfm2_hip_benchmark import PROFILE
    from tools.model_benchmark import device_for, prompts

    assert digest(PROFILE.checkpoint) == PROFILE.checkpoint_sha256
    reference = read_program(PROFILE.program)
    graphs = [
        (
            row["phase"],
            Graph.from_metadata(
                json.loads((PROFILE.program / row["path"]).read_text())["forward"]
            ),
        )
        for row in reference["phases"]
        if row["phase"] == "decode"
        or (row["phase"] == "prefill" and row["chunk"] == 32)
    ]
    metadata = dict(
        purpose="diagnostic",
        provider="hip",
        target=PROFILE.target,
        model=PROFILE.model,
        protocol="hip-compiled-projection-correctness-v1",
        checkpoint_sha256=PROFILE.checkpoint_sha256,
        prompt=prompts(32, PROFILE.vocab),
        search_scope=["parallel_linear", "rms_projection_prefix", "parallel_q16"],
        programs=[],
    )
    recorder = Recorder(
        Path("build/hip-dispatch-history"),
        metadata,
        dependency_sources={"tensor": Path(tensor.__file__).resolve().parents[2]},
        change="Compare compiled HIP projection fusion and scheduling with ordered execution",
    )
    print("HIP projection diagnostic", recorder.id, flush=True)
    row = dict(case=dict(batch=1, prompt=32, generated=9), status="error", samples=[])
    out = Path("build/hip-projection-diagnostic")
    try:
        cases = []
        if os.environ.get("AKAS_HIP_ORACLE") == "1":
            cases = _teacher_cases(PROFILE)
            metadata.update(
                oracle="NumPy FP64, GGUF host dequantization", teacher_cases=cases
            )
        with device_for(PROFILE) as device:
            metadata["device"] = dict(device.info)
            schedules, metadata["incumbents"] = seed(
                "benchmarks",
                graphs,
                provider="hip",
                target=PROFILE.target,
                checkpoint_sha256=PROFILE.checkpoint_sha256,
                hardware=device.info["name"],
            )
            if bundle := os.environ.get("AKAS_HIP_DECODE_PROFILE"):
                from tensor.compiler.search import ScheduleProfile

                source = Path(bundle)
                decode = next(
                    p for p in read_program(source)["phases"] if p["phase"] == "decode"
                )
                profile = json.loads((source / decode["path"]).read_text())["tuning"][
                    "profile"
                ]

                def component(entry):
                    return (
                        entry["operation"] in ("rms", "linear")
                        and entry["parameters"].get("r") == 1
                    )

                entries = [e for e in schedules.data["entries"] if not component(e)]
                entries.extend(e for e in profile["entries"] if component(e))
                schedules = ScheduleProfile({**schedules.data, "entries": entries})
                metadata.update(
                    decode_program_sha256=digest(source / "program.json"),
                    profile=schedules.data,
                )
            results = []
            for fused, queues, prefix in (
                (False, 1, 0),
                (False, 2, 0),
                (True, 1, 0),
                (True, 2, 0),
                (True, 1, 1024),
                (True, 2, 1024),
            ):
                policy = {
                    **reference["policy"],
                    "linear": {
                        **reference["policy"]["linear"],
                        "parallel_projections": fused,
                        "projection_prefix_words": prefix,
                    },
                    "dispatch": {"queues": queues},
                }
                program = compile_checkpoint(
                    PROFILE.model_class,
                    PROFILE.checkpoint,
                    out,
                    checkpoint_options={"tokenizer": False},
                    provider="hip",
                    target=PROFILE.target,
                    geometries=[(1, 1), (1, 32)],
                    max_requests=1,
                    max_context=reference["max_context"],
                    model_options=reference["model_options"],
                    schedules=schedules,
                    policy=policy,
                    device=device,
                    latency_history=False,
                    search_settings=SearchSettings(
                        budget=3,
                        cover_implementations=True,
                        only=tuple(metadata["search_scope"]),
                    ),
                )
                recorder.program(out)
                decode = next(p for p in program["phases"] if p["phase"] == "decode")
                phase = json.loads((out / decode["path"]).read_text())
                ops = [
                    c
                    for c in phase["forward"]["calls"]
                    if c["kind"] == "parallel_linear"
                ]
                assert bool(ops) == fused
                assert all(
                    c["parameters"].get("prefix_words", 0) == prefix for c in ops
                )
                if fused:
                    trace = phase["tuning"]["operations"]
                    assert {op["kind"] for op in trace} == set(
                        metadata["search_scope"][: 2 if prefix else 1]
                    )
                    assert all(
                        op["coverage"]
                        and all(c["status"] == "passed" for c in op["coverage"])
                        for op in trace
                    )
                    for kernel in phase["kernels"].values():
                        if kernel["kind"] in metadata["search_scope"]:
                            recorder.artifact(
                                out / kernel["path"], f"regions/{kernel['sha256']}.tbin"
                            )
                            _retain_isa(
                                out / kernel["path"],
                                recorder,
                                f"regions/{kernel['sha256']}",
                            )
                with (
                    PROFILE.model_class(
                        PROFILE.checkpoint,
                        out,
                        device,
                        checkpoint_options={"tokenizer": False},
                        graphs=True,
                    ) as model,
                    Session(model, batch=1, chunk=32) as session,
                ):
                    for _ in range(2):
                        session.reset()
                        output = [int(session.prefill(metadata["prompt"])[0])]
                        for _ in range(8):
                            output.append(int(session.step([output[-1]])[0]))
                        logits = session.read_feature("logits").copy()
                        assert np.isfinite(logits).all()
                        results.append((output, logits))
                    groups = sum(
                        len(g) > 1
                        for frame in model.batches.frames.values()
                        for g in getattr(frame.forward.graph, "groups", ())
                    )
                    assert bool(groups) == (queues > 1)
                    agreement = _teacher_agreement(session, cases) if cases else None
                    require = os.environ.get("AKAS_HIP_REQUIRE_OVERLAP") == "1"
                    if require or os.environ.get("AKAS_HIP_TRACE_BLOCKS") == "1":
                        timeline = _trace_projections(
                            session,
                            phase,
                            out,
                            recorder,
                            metadata["prompt"],
                            results[0],
                        )
                        metadata.setdefault("traces", []).append(timeline)
                        if require and fused:
                            assert all(
                                len(f["overlaps"]) == (6 if prefix else 3)
                                for f in timeline["frames"]
                            )
                        if not fused and queues == 1:
                            assert not any(f["overlaps"] for f in timeline["frames"])
                metadata["programs"].append(
                    dict(
                        sha256=digest(out / "program.json"),
                        queues=queues,
                        parallel_groups=groups,
                        decode_calls=len(phase["forward"]["calls"]),
                        fused_projections=len(ops),
                        projection_prefix_words=prefix,
                        teacher_forced=agreement,
                        algorithms=[c["parameters"]["algorithms"] for c in ops],
                        output_ids=output,
                        max_logit_error=float(np.max(np.abs(logits - results[0][1]))),
                    )
                )
                print(
                    "queues",
                    queues,
                    "regions",
                    len(ops),
                    "prefix",
                    prefix,
                    "top1 matches",
                    agreement and agreement["matches"],
                    flush=True,
                )
        if cases:
            baseline = metadata["programs"][0]["teacher_forced"]
            assert all(p["teacher_forced"] == baseline for p in metadata["programs"])
            assert baseline["matches"] / baseline["tokens"] >= 0.9
        for output, logits in results:
            assert output == results[0][0]
            assert logits.tobytes() == results[0][1].tobytes()
        row.update(status="ok", output_ids=results[0][0], bitwise_logits=True)
    except BaseException as exc:
        row["error"] = str(exc)
        raise
    finally:
        record = recorder.update(
            dict(schema="akas.benchmark.v1", metadata=metadata, results=[row]),
            final=True,
        )
    assert record["status"] == "passed"
