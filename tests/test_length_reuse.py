from akas.optimization.latency import OperationLatencyHistory, length_class
from akas.compilation.tuning import Workload, Measurement, tune, coverage_gaps
from akas.kernels.spec import Implementation


def test_nearest_schedule_is_not_transferred_evidence(tmp_path):
    history = OperationLatencyHistory(tmp_path)
    target = dict(provider="cuda", target="sm_89", device="L40S")
    for r in (512, 8192):
        history.record(
            "fp8_expert_swiglu",
            dict(r=r, rows=r, top=4, k=2048),
            dict(tile=r // 64),
            r / 1e6,
            **target,
        )
    shape = dict(r=6144, rows=6144, top=4, k=2048)
    assert history.best("fp8_expert_swiglu", shape, **target) is None
    assert history.seed("fp8_expert_swiglu", shape, **target) == {"tile": 128}
    assert history.seed("fp8_expert_swiglu", dict(shape, top=2), **target) is None
    assert history.seed("fp8_expert_swiglu", shape, **dict(target, device="L4")) is None
    assert not history.profile([("fp8_expert_swiglu", shape)], **target).data["entries"]


def test_stateful_transfer_requires_compatible_state_mode(tmp_path):
    history = OperationLatencyHistory(tmp_path)
    target = dict(provider="cuda", target="sm_89")
    for kind in ("conv", "gdn_chunk_recurrent", "selective_scan", "rnn"):
        assert length_class(kind) == "stateful"
        p = dict(slots=1, chunk=512, length=3, initial_state=True, tile=32)
        history.record(kind, p, {"threads": 128}, 0.1, **target)
        assert history.seed(kind, dict(p, slots=4, chunk=2048), **target) == {
            "threads": 128
        }
        for changed in (
            dict(initial_state=False),
            dict(chunk=1),
            dict(length=4),
            dict(tile=64),
        ):
            assert history.seed(kind, {**p, **changed}, **target) is None
    for kind in ("attention_block", "full_attention", "unknown"):
        p = dict(r=512, capacity=2048)
        history.record(kind, p, {"threads": 128}, 0.1, **target)
        assert history.seed(kind, dict(p, capacity=8192), **target) is None
        assert history.seed(kind, dict(p, r=1024), **target) is None


def test_attention_tiles_follow_query_and_kv_geometry_without_sharing_latency(tmp_path):
    history = OperationLatencyHistory(tmp_path)
    hw = dict(provider="cuda", target="sm_89")
    p = dict(
        r=512,
        chunk=512,
        h=32,
        kh=8,
        d=64,
        capacity=8192,
        kv_dtype="sealkv",
        staged_mixed=True,
    )
    for kind in (
        "attention",
        "causal_grouped",
        "sealkv_stage",
        "window_attention",
        "relative_prefill_attention",
        "relative_attention_webgpu",
    ):
        assert length_class(kind) == "variable_state"
        history.record(kind, p, dict(key_rows=64), 0.001, **hw)
        history.record(kind, dict(p, capacity=131072), dict(key_rows=128), 0.01, **hw)
        dest = dict(p, capacity=65536, r=2048, chunk=1024)
        assert history.seed(kind, dest, **hw) == dict(key_rows=128)
        assert history.best(kind, dest, **hw) is None
        explicit_slots = dict(dest, slots=2)
        del explicit_slots["r"]
        assert history.seed(kind, explicit_slots, **hw) is None
        for change in (
            dict(kh=4),
            dict(d=128),
            dict(kv_dtype="fp8"),
            dict(chunk=1),
            dict(staged_mixed=False),
            dict(window=256),
            dict(causal=False),
        ):
            assert history.seed(kind, {**dest, **change}, **hw) is None


def test_live_history_controls_seed_even_with_a_fixed_capacity(tmp_path):
    history = OperationLatencyHistory(tmp_path)
    hw = dict(provider="cuda", target="sm_89")
    p = dict(slots=1, chunk=512, capacity=131072, kv_dtype="fp8", splits=8)
    for prefix, tile in [(0, 32), (4096, 64), (65536, 128)]:
        history.record(
            "attention_chunk_partial",
            dict(p, prefix_length=prefix),
            dict(key_rows=tile),
            0.001,
            **hw,
        )
    for prefix, tile in [(1, 32), (2048, 64), (48000, 128)]:
        dest = dict(p, slots=2, prefix_length=prefix)
        assert history.seed("attention_chunk_partial", dest, **hw) == dict(
            key_rows=tile
        )
        assert history.best("attention_chunk_partial", dest, **hw) is None
    assert length_class("kv_stage") == "variable_state"
    # Merge reads one reduction record per split, regardless of the KV length.
    assert length_class("attention_merge") == "invariant"


def test_decode_transfer_keeps_split_contract_and_searches_new_kv_length(tmp_path):
    history = OperationLatencyHistory(tmp_path)
    hw = dict(provider="cuda", target="sm_89")
    p = dict(
        r=1, h=32, kh=8, d=64, capacity=8192, splits=16, decode_precision="float16"
    )
    kind = "attention_partial"
    variant = Implementation(
        kind,
        "test",
        "reference",
        factory="decode",
        space=(("key_rows", (32, 64, 128)),),
    )
    hint = dict(implementation=variant.identifier, key_rows=64)
    history.record(kind, p, hint, 0.001, **hw)
    dest = dict(p, r=4, chunk=1, capacity=131072)
    assert history.seed(kind, dest, **hw) == hint
    assert history.seed(kind, dict(dest, splits=32), **hw) is None
    assert history.seed(kind, dict(dest, decode_precision="bfloat16"), **hw) is None
    seen = []

    def measure(item, params, workload):
        assert params["capacity"] == 131072
        tile = params.get("key_rows")
        seen.append(tile)
        return Measurement({None: 5, 32: 4, 64: 2, 128: 1}[tile], True)

    result = tune(
        kind,
        dest,
        [Workload("decode")],
        measure,
        contract="reference",
        phase="decode",
        catalog=[variant],
        latency_history=history,
        budget=3,
        **hw,
    )
    assert seen[:2] == [None, 64] and result.trials == 3
    assert result.schedule == {"key_rows": 128}

    # A multi-workload selector need not include the physical KV extent.
    # The nearest hint should start the search, even if it wins at only one
    # length and therefore cannot be the final choice.
    measured = []

    def by_length(item, params, workload):
        tile = params.get("key_rows")
        measured.append((params["capacity"], tile))
        if tile == 64:
            return Measurement(1 if params["capacity"] == 4096 else 6, True)
        return Measurement({None: 5, 32: 4, 128: 2}[tile], True)

    result = tune(
        kind,
        {k: v for k, v in dest.items() if k != "capacity"},
        [Workload("short", {"capacity": 4096}), Workload("long", {"capacity": 131072})],
        by_length,
        contract="reference",
        phase="decode",
        catalog=[variant],
        latency_history=history,
        budget=3,
        **hw,
    )
    assert measured[2:4] == [(4096, 64), (131072, 64)]
    assert result.schedule == {"key_rows": 128}


def test_reuse_requalifies_and_falls_back_to_beam(tmp_path):
    target = dict(provider="cuda", target="sm_89")
    history = OperationLatencyHistory(tmp_path)
    choice = Implementation(
        "linear", "fake", "reference", factory="linear", space=(("tile", (16, 32, 64)),)
    )
    history.record(
        "linear",
        dict(r=2048, k=128),
        dict(implementation=choice.identifier, tile=32),
        0.001,
        **target,
    )
    seen = []

    def measure(item, p, w):
        seen.append(p.get("tile"))
        assert p["r"] == 1024
        return Measurement(
            {None: 5, 16: 4, 32: time, 64: 1}[p.get("tile")], p.get("tile") != reject
        )

    for reject, time, expected, trials in [
        (0, 2, 32, 1),
        (32, 2, 64, 3),
        (0, 6, 64, 3),
    ]:
        seen.clear()
        result = tune(
            "linear",
            dict(r=1024, k=128),
            [Workload("short")],
            measure,
            contract="reference",
            catalog=[choice],
            budget=3,
            latency_history=history,
            **target,
        )
        assert seen[:2] == [None, 32]
        assert result.trials == trials
        assert result.schedule == {"tile": expected}
    assert coverage_gaps({"excluded": ["frozen"]}) == {
        "frozen": ["outside search scope"]
    }
