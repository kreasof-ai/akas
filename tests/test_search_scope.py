from types import SimpleNamespace
from akas.compilation.compile import plan, build
from akas.compilation.tuning import SearchSettings, Measurement, tune, Workload
from akas.graph import Graph
from akas.kernels.spec import Implementation
from akas.optimization.latency import OperationLatencyHistory


def test_scoped_build_retains_archived_kernel_without_qualifying_it(
    tmp_path, monkeypatch
):
    from tensor.compiler.search import ScheduleProfile
    from akas.compilation import compile as compiler
    from akas.optimization.coverage import check_phase

    hardware = dict(provider="cuda", target="sm_89")
    params = dict(r=4, c=32)
    graph = Graph(contract="reference")
    buf = graph.buffer("x", (128,), "float32")
    graph("add", params, buf, buf, buf)
    catalog = [
        Implementation("add", "base", "reference", factory="kernel", priority=2),
        Implementation(
            "add",
            "archived",
            "reference",
            factory="kernel",
            space=(("threads", (64, 128)),),
        ),
    ]
    archive = ScheduleProfile(
        dict(
            schema="tensor.schedule-profile.v1",
            **hardware,
            entries=[
                dict(
                    operation="add",
                    parameters=params,
                    schedule=dict(implementation=catalog[1].identifier, threads=128),
                )
            ],
        )
    )
    bundle = plan(graph, schedules=archive, catalog=catalog, **hardware)
    archived = bundle.kernels[0]
    emitted = []

    def emit(out, kernel, **options):
        emitted.append(kernel)
        return {"schedule": kernel.schedule}

    monkeypatch.setattr(compiler, "compile_kernel", emit)
    history = OperationLatencyHistory(tmp_path / "history")
    manifest = build(
        bundle,
        tmp_path,
        search_settings=SearchSettings(only=("attention",)),
        device=SimpleNamespace(info=hardware),
        latency_history=history,
    )
    assert emitted == [archived]
    assert manifest["tuning"]["profile"]["entries"] == []
    assert check_phase(manifest["tuning"], "prefill")
    assert history.best("add", params, **hardware) is None


def test_coverage_visits_every_family_after_successful_transfer(tmp_path):
    hardware = dict(provider="cuda", target="sm_89")
    catalog = [
        Implementation(
            "linear",
            name,
            "reference",
            factory="kernel",
            space=(("tile", (16, 32, 64)),),
            priority=priority,
        )
        for priority, name in enumerate(("fast", "base"))
    ]
    history = OperationLatencyHistory(tmp_path)
    history.record(
        "linear",
        dict(r=512, k=128),
        dict(implementation=catalog[0].identifier, tile=32),
        0.001,
        **hardware,
    )
    seen = []

    def measure(item, p, w):
        seen.append((item.module, p.get("tile")))
        return Measurement(2 if item.module == "base" else 1, True)

    result = tune(
        "linear",
        dict(r=1024, k=128),
        [Workload("larger")],
        measure,
        contract="reference",
        catalog=catalog,
        budget=6,
        cover_implementations=True,
        latency_history=history,
        **hardware,
    )
    assert seen == [("base", None), ("fast", 32), ("base", 16)]
    assert result.implementation == catalog[0].identifier


def test_staged_cost_counts_prefix_pairs_not_full_square():
    from akas.benchmarking.scaling import staged_prefill_cost

    options = dict(
        chunk=2048,
        layers=10,
        query_heads=32,
        kv_heads=8,
        depth=64,
        query_rows=128,
        key_rows=64,
        compute_tflops=362.05,
        bandwidth_gbs=864,
        base_seconds_per_token=1 / 27000,
        miss_fraction=1,
    )
    full = staged_prefill_cost(4096, **options)
    start = staged_prefill_cost(2048, **options)
    suffix = staged_prefill_cost(2048, prefix=2048, **options)
    assert full["useful_flops"] == 4096 * 4097 * 40960
    for metric in ("useful_flops", "issued_flops", "kv_tile_bytes", "stage_bytes"):
        assert full[metric] == start[metric] + suffix[metric]
    assert full["issued_flops"] > full["useful_flops"]
    long = staged_prefill_cost(131072, **options)
    larger = staged_prefill_cost(131072, **dict(options, chunk=8192))
    assert long["kv_tile_bytes"] == larger["kv_tile_bytes"]
    assert long["workspace_bytes"] > larger["workspace_bytes"]
    calibrated = staged_prefill_cost(131072, **options, stage_bandwidth_gbs=432)
    assert calibrated["staging_seconds"] == 2 * long["staging_seconds"]
    assert calibrated["kv_seconds"] == long["kv_seconds"]
    assert (
        calibrated["projected_tokens_per_second"] < long["projected_tokens_per_second"]
    )


def test_transfer_can_unlock_bounded_conv_tile(tmp_path):
    # 8192 rows would exceed SM89 shared memory if the default covered the
    # whole chunk. A previously measured 32-row time tile still fits.
    history = OperationLatencyHistory(tmp_path)
    hardware = dict(provider="cuda", target="sm_89")
    p = dict(r=1, chunk=2048, c=2048, length=3, output_dtype="float16")
    schedule = dict(
        implementation="convolution.cuda.parallel_prefill",
        time_tile=32,
        columns=16,
        threads=128,
    )
    history.record("conv", p, schedule, 0.001, **hardware)

    def measure(variant, params, workload):
        assert params["chunk"] == 8192
        return Measurement(1 if params.get("time_tile") == 32 else 2, True)

    result = tune(
        "conv",
        dict(p, chunk=8192),
        [Workload("long")],
        measure,
        contract="reference",
        latency_history=history,
        **hardware,
    )
    assert result.implementation == schedule["implementation"]
    assert result.schedule["time_tile"] == 32 and result.trials == 1


def test_reuse_actual_scan_frame_and_sequence_axes(tmp_path):
    history = OperationLatencyHistory(tmp_path)
    hardware = dict(provider="webgpu", target="webgpu-portable-v1")
    p = dict(sequences=1, frames=512, c=2048, s=128)
    hint = dict(implementation="mamba.webgpu.selective_scan", rows_per_block=4)
    history.record("selective_scan", p, hint, 0.002, **hardware)
    assert (
        history.seed("selective_scan", dict(p, frames=1024, sequences=3), **hardware)
        == hint
    )
    assert history.seed("selective_scan", dict(p, frames=1), **hardware) is None
    assert history.seed("selective_scan", dict(p, s=64), **hardware) is None
