"""Automatic prefix checkpoints, tiering, and exact state restoration."""

from types import SimpleNamespace

import numpy as np
import pytest

from akas import Engine, EngineConfig
from akas.cache import (
    CacheConfig,
    CostModel,
    RamBackend,
    SSDBackend,
    StateLayout,
    TierCost,
    key_for,
    make_checkpoint,
)
from akas.cache.transfer import export_slot, restore_slot
from akas.execution.state import StatePool


class Buffer:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.dtype = str(self.values.dtype)
        self.nbytes = self.values.nbytes

    def to_numpy(self):
        return self.values

    def to_bytes(self):
        return self.values.tobytes()


class FakeExecutor:
    """Small slot-state model with slot-dependent bytes but slot-free outputs."""

    def __init__(self, capacity=3, context=32, vocab=100):
        self.capacity = capacity
        self.context = context
        self.config = SimpleNamespace(vocab=vocab)
        self.state = StatePool(capacity)
        self.positions = self.state.positions
        self.pending = self.state.pending
        self.batches = SimpleNamespace(
            states={
                "positions": Buffer(np.zeros(capacity, dtype="int32")),
                "kv": Buffer(np.zeros((capacity, 2, 4), dtype="float32")),
                "recurrent": Buffer(np.zeros((capacity, 3), dtype="float32")),
            }
        )
        self.device = SimpleNamespace(
            info={"provider": "cpu"},
            synchronize=lambda: None,
            write=lambda buffer, values: buffer.values.__setitem__(
                slice(None), np.asarray(values)
            ),
        )

    def _reset(self, slot):
        self.batches.states["positions"].values[slot] = 0
        self.batches.states["kv"].values[slot] = 0
        self.batches.states["recurrent"].values[slot] = 0

    def admit(self):
        slot = self.state.free_slots()[0]
        return self.state.reserve(slot, reset=self._reset)

    def admit_at(self, slot):
        return self.state.reserve(slot, reset=self._reset)

    def release(self, slot):
        self.state.free(slot, release=self._reset)

    def retain(self, slot):
        return self.state.retain(slot)

    def reclaim(self, slot, generation):
        return self.state.reclaim(slot, generation)

    def discard_retained(self, slot, generation):
        self.state.discard_retained(slot, generation, release=self._reset)

    def has_free_slot(self):
        return bool(self.state.free_slots())

    def export_state(self, slot, layout):
        self.state.check(slot)
        return export_slot(self, layout, slot)

    def restore_state(self, slot, checkpoint):
        layout = StateLayout.from_executor(self)
        if layout.digest() != checkpoint.manifest["layout"]["digest"]:
            raise ValueError("state layout mismatch")
        restore_slot(self, layout, slot, checkpoint.payload)
        self.positions[slot] = checkpoint.position

    def _apply(self, slot, sequence):
        kv = self.batches.states["kv"].values
        recurrent = self.batches.states["recurrent"].values
        for token in sequence:
            position = int(self.positions[slot])
            kv[slot, 0, position % 4] = token
            kv[slot, 1, position % 4] = token + 1
            recurrent[slot, 0] = (recurrent[slot, 0] + token) % 100
            recurrent[slot, 1] = (recurrent[slot, 1] + token * token) % 100
            recurrent[slot, 2] = (recurrent[slot, 2] + 1) % 100
            self.positions[slot] += 1
        self.batches.states["positions"].values[slot] = self.positions[slot]
        return int(
            (recurrent[slot, 0] + 2 * recurrent[slot, 1] + recurrent[slot, 2]) % 100
        )

    def prefill_batch(self, requests, sequences, chunk):
        return [
            self._apply(request.slot, sequence)
            for request, sequence in zip(requests, sequences)
        ]

    def decode(self, slots, tokens):
        return [
            self._apply(slot, [token]) for slot, token in zip(slots, tokens)
        ]

    def close(self):
        self.state.clear()


def drain(engine):
    for _ in range(10000):
        if not engine.step():
            return
    raise AssertionError("scheduler did not drain")


def run_requests(cache, prompts, limit=5):
    model = FakeExecutor()
    engine = Engine(
        model,
        config=EngineConfig(prefill_chunk=2, prefill_priority=True),
        cache=cache,
    )
    requests = []
    for prompt in prompts:
        request = engine.submit(prompt, max_tokens=limit)
        requests.append(request)
        drain(engine)
    outputs = [request.output for request in requests]
    computed = engine.scheduler.stats["prefill_tokens"]
    stats = dict(engine.cache.stats)
    engine.close()
    return outputs, computed, stats, model


def test_fetch_model_matches_remote_cache_paper_equations():
    model = CostModel(
        52_200,
        48_400,
        {"remote": TierCost(10.76e9, 0.33), "slow": TierCost(1.71e9, 0.33)},
    )
    assert model.recompute_seconds(16_000) == pytest.approx(0.306513, rel=1e-4)
    assert model.break_even_bandwidth() == pytest.approx(2.52648e9)
    assert model.minimum_tokens("slow") == float("inf")
    assert model.minimum_tokens("remote") == pytest.approx(22_511.85, rel=1e-4)
    assert not model.should_fetch("slow", 16_000)
    assert model.should_fetch("remote", 1_000_000)
    assert model.queue_utilization("slow", 16_000, 1.21) > 0.5


def test_streaming_crossover_depends_on_the_physical_batch_and_suffix():
    from akas.cache import StreamingCost

    model = StreamingCost()

    def decide(batch, suffix, disk=False, ranges=0):
        size = batch * 12_000_000
        return model.estimate(
            [(size, size if disk else 0)] * 5,
            [(8192, suffix)] * batch,
            ssd_bandwidth=2e9,
            ranges=ranges,
        )

    assert not decide(1, 2048)["worth_streaming"]
    assert decide(1, 2048, ranges=640)["worth_streaming"]
    assert decide(4, 2048)["worth_streaming"]
    assert not decide(4, 1)["worth_streaming"]
    assert decide(1, 2048, disk=True)["worth_streaming"]
    with pytest.raises(ValueError):
        StreamingCost(staging_bandwidth=0)


def test_double_buffer_waits_for_old_dma_and_overlaps_next_compute():
    from akas.cache import StreamingCost

    model = StreamingCost(
        staging_bandwidth=10, dma_bandwidth=1, bulk_bandwidth=1,
        setup_seconds=0, group_seconds=0, attention_seconds_per_pair=0,
        prefill_tokens_per_second=1,
    )
    # One second to stage each group, ten to upload, five to compute.
    # Last upload ends at t=31, last computation ends at t=36.
    costs = model.estimate([(10, 0)] * 3, [(0, 15)], ssd_bandwidth=1)
    assert costs["stream_seconds"] == 36
    assert costs["bulk_seconds"] == 45


def test_checkpoint_bytes_round_trip_through_ram_and_ssd(tmp_path):
    model = FakeExecutor()
    layout = StateLayout.from_executor(model)
    slot = model.admit()
    model.batches.states["kv"].values[slot] = np.arange(8).reshape(2, 4)
    model.batches.states["recurrent"].values[slot] = [1, 2, 3]
    model.batches.states["positions"].values[slot] = 4
    model.positions[slot] = 4
    state = export_slot(model, layout, slot)
    key = key_for("tenant", "model", layout, [1, 2, 3, 4], "prompt")
    checkpoint = make_checkpoint(
        namespace="tenant",
        model="model",
        layout=layout,
        tokens=np.array([1, 2, 3, 4], dtype=np.int32),
        position=4,
        next_token=9,
        kind="prompt",
        state=state,
        auxiliary={"proposer": b"\x01\x02\x03"},
    )
    assert checkpoint.auxiliary == {"proposer": b"\x01\x02\x03"}
    ram = RamBackend(1 << 20)
    assert ram.put(key, checkpoint)
    assert ram.get(key).payload == checkpoint.payload
    assert ram.get(key).auxiliary == checkpoint.auxiliary

    ssd = SSDBackend(tmp_path, 1 << 20)
    assert ssd.put(key, checkpoint)
    assert not list(tmp_path.glob("*.tmp-*"))
    restored = ssd.get(key)
    assert restored.payload == checkpoint.payload
    assert restored.auxiliary == checkpoint.auxiliary
    assert [entry.key for entry in ssd.scan()] == [key]
    mapped = ssd.get(key, mapped=True)
    ssd.discard(key)
    assert isinstance(mapped.payload["kv"], memoryview)
    assert mapped.payload == checkpoint.payload
    ram.close()
    ssd.close()


def test_export_restore_preserves_quantized_and_recurrent_bytes_in_another_slot():
    model = FakeExecutor(capacity=4)
    model.batches.states["payload"] = Buffer(
        np.arange(4 * 6, dtype=np.uint8).reshape(4, 6)
    )
    model.batches.states["scales"] = Buffer(
        np.arange(4 * 2, dtype=np.float32).reshape(4, 2)
    )
    layout = StateLayout.from_executor(model)
    model.admit_at(0)
    source = model.admit_at(1)
    target = model.admit_at(3)
    model.batches.states["payload"].values[source] = [10, 20, 30, 40, 50, 60]
    model.batches.states["payload"].values[target] = 99
    model.batches.states["payload"].values[0] = 0
    model.batches.states["payload"].values[2] = 0
    model.batches.states["scales"].values[source] = [0.25, 0.5]
    model.batches.states["recurrent"].values[source] = [7, 8, 9]
    model.positions[source] = 11
    model.batches.states["positions"].values[source] = 11
    before = {name: buffer.to_bytes() for name, buffer in model.batches.states.items()}

    payload = export_slot(model, layout, source)
    # Mutating the live source after export cannot alter immutable checkpoint bytes.
    model.batches.states["payload"].values[source] = 0
    restore_slot(model, layout, target, payload)
    model.positions[target] = 11

    assert export_slot(model, layout, target) == payload
    assert model.batches.states["payload"].values[0].tolist() == [0] * 6
    assert model.batches.states["payload"].values[2].tolist() == [0] * 6
    assert before["payload"] != model.batches.states["payload"].to_bytes()
    assert payload["payload"] == bytes([10, 20, 30, 40, 50, 60])


@pytest.mark.parametrize(
    "position,sealed",
    [(1, 0), (129, 0), (384, 0), (385, 16), (400, 16), (401, 32), (512, 128)],
)
def test_sealkv_prefix_restores_live_rows_and_clears_stale_slots(
    tmp_path, position, sealed
):
    from akas.cache.transfer import copy_slot
    from akas.quantization.kv.sealkv.definition import geometry

    model = FakeExecutor(context=512)
    model.program = {"model_options": {"kv_dtype": "sealkv"}}
    fields = geometry(model.context)
    states = model.batches.states
    source, destination = 1, 2
    rng = np.random.default_rng(17)
    for plane in ("kc", "vc", "ks", "vs"):
        shape = (128, 32) if plane.endswith("c") else (fields["stride"],)
        values = np.zeros((3, 2, *shape), dtype="uint8")
        values[destination] = 255
        for head in values[source]:
            data = rng.integers(1, 255, head.shape, dtype="uint8")
            if plane.endswith("c"):
                head[:sealed] = data[:sealed]
            else:
                for start, size in (
                    (0, 16 + min(position, 384) * 128),
                    (fields["scales"], sealed * 2),
                    (fields["means"], sealed // 16 * 72),
                    (fields["flags"], sealed // 16),
                ):
                    head[start : start + size] = data[start : start + size]
        states[f"blk.2.{plane}"] = Buffer(values)
    states["positions"].values[source] = model.positions[source] = position
    states["recurrent"].values[source] = [11, 12, 13]
    full = StateLayout.from_executor(model)
    packed = full.for_prefix(position)
    reference = export_slot(model, full, source)
    args = dict(
        namespace="test",
        model="test",
        tokens=np.arange(position),
        position=position,
        next_token=19,
        kind="prompt",
    )
    legacy = make_checkpoint(**args, layout=full, state=reference)
    cp = make_checkpoint(
        **args, layout=packed, state=export_slot(model, packed, source)
    )
    assert cp.key == legacy.key
    assert legacy.transfer_layout(full) == full
    assert ("packing" in cp.manifest) == (position < model.context)
    assert packed.stored_kv_bytes == 4 * (
        16 + min(position, 384) * 128 + sealed // 16 * 617
    )
    ssd = SSDBackend(tmp_path, 1 << 20)
    assert ssd.put(cp.key, cp)
    restored = ssd.scan()[0]
    restore_slot(model, restored.transfer_layout(full), destination, restored.payload)
    assert export_slot(model, full, destination) == reference
    copy_slot(model, source, 0, packed)
    assert export_slot(model, full, 0) == reference
    assert export_slot(model, full, source) == reference
    restored.payload["blk.2.kc"] += b"x"
    with pytest.raises(ValueError, match="array layout mismatch"):
        restored.transfer_layout(full)
    ssd.close()


def test_small_linear_state_is_separated_from_streamed_kv():
    from akas.cache import StateBlock

    layout = StateLayout(
        (
            StateBlock("blk.0.conv_state", (4096,), "float32", 16384),
            StateBlock("blk.2.kc", (8, 1792, 32), "uint8", 458752),
            StateBlock("blk.2.ks", (8, 57456), "uint8", 459648),
            StateBlock("blk.2.vc", (8, 1792, 32), "uint8", 458752),
            StateBlock("blk.2.vs", (8, 57456), "uint8", 459648),
            StateBlock("positions", (), "int32", 4),
        )
    )
    assert [block.name for block in layout.small_blocks] == [
        "blk.0.conv_state",
        "positions",
    ]
    assert sorted(layout.kv_layers()) == [2]
    assert [block.name for block in layout.kv_layers()[2]] == [
        "blk.2.kc",
        "blk.2.ks",
        "blk.2.vc",
        "blk.2.vs",
    ]


def test_gpu_warm_reuse_keeps_prompt_checkpoint_and_skips_prefill():
    outputs, computed, stats, _ = run_requests(
        CacheConfig(gpu_slots=1, ram_bytes=0),
        [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
    )
    assert outputs[0] == outputs[1] == outputs[2]
    assert stats["gpu_hits"] == 2
    assert stats["misses"] == 1
    assert computed == 3


def test_ram_and_ssd_restore_match_cold_output(tmp_path):
    cold, cold_computed, _, _ = run_requests(
        CacheConfig(gpu_slots=0, ram_bytes=1 << 20),
        [[4, 5, 6, 7]],
    )
    warm, computed, stats, _ = run_requests(
        CacheConfig(gpu_slots=0, ram_bytes=1 << 20),
        [[4, 5, 6, 7], [4, 5, 6, 7]],
    )
    assert warm[0] == warm[1] == cold[0]
    assert stats["ram_hits"] == 1
    assert computed == cold_computed == 4

    path = tmp_path / "ssd"
    config = CacheConfig(
        gpu_slots=0, ram_bytes=0, ssd_path=str(path), ssd_bytes=1 << 20
    )
    first, _, _, _ = run_requests(config, [[8, 9], [8, 9]])
    # A fresh executor scans the committed SSD checkpoint before serving.
    second, computed, stats, _ = run_requests(config, [[8, 9]])
    assert first[0] == first[1] == second[0]
    assert stats["ssd_hits"] == 1
    assert computed == 0


def test_prompt_only_cache_adapter_can_handle_multiple_prefill_turns():
    def build(executor, *, owner):
        cache = CacheConfig(gpu_slots=0).build(executor, owner=owner)
        return SimpleNamespace(
            admit_request=cache.admit_request,
            checkpoint_request=cache.checkpoint_request,
            finish_request=cache.finish_request,
            close=cache.close,
            stats=cache.stats,
        )

    prompt = list(range(7))
    outputs, computed, stats, _ = run_requests(
        SimpleNamespace(build=build), [prompt, prompt]
    )
    assert outputs[0] == outputs[1]
    assert computed == len(prompt)
    assert stats["ram_hits"] == 1


def test_benchmark_separates_prefill_decode_and_end_to_end_rates():
    from akas.benchmarking.cache import request_metrics
    from akas.requests import Request

    request = Request([1, 2, 3], 2)
    request.submitted_at = 10.0
    request.admitted_at = 10.1
    request.first_token_at = 10.4
    request.finished_at = 10.6
    request.output = [4, 5]
    metrics = request_metrics(request, computed_tokens=3)
    assert metrics["prefill_seconds"] == pytest.approx(0.3)
    assert metrics["prefill_tokens_per_second"] == pytest.approx(10.0)
    assert metrics["decode_seconds"] == pytest.approx(0.2)
    assert metrics["decode_tokens_per_second"] == pytest.approx(5.0)
    assert metrics["throughput_tokens_per_second"] == pytest.approx(2 / 0.6)


def test_record_accepts_tier_annotated_metrics(tmp_path):
    from akas.benchmarking.cache import record

    metrics = dict(
        tier="gpu",
        prompt_tokens=2,
        completion_tokens=1,
        prompt_tokens_computed=0,
        cached_tokens=2,
        restored_bytes=0,
        queue_seconds=0.1,
        prefill_seconds=0.0,
        prefill_tokens_per_second=0.0,
        ttft_seconds=0.1,
        decode_seconds=0.1,
        decode_tokens_per_second=0.0,
        total_seconds=0.2,
        throughput_tokens_per_second=5.0,
        peak_gpu_bytes=0,
        peak_host_rss_bytes=0,
    )
    recorder = record(tmp_path, {"protocol": "cache-tier-v1"}, {"gpu": metrics})
    assert recorder.record["status"] == "passed"
    mismatched = {
        "gpu-turn2-p2": dict(metrics, output_ids=[42]),
        "cold-turn1-p2": dict(metrics, output_ids=[42]),
        "cold-turn2-p2": dict(metrics, output_ids=[43]),
    }
    run = record(tmp_path, {"protocol": "cache-tier-v1"}, mismatched).record
    assert run["status"] == "failed"
    assert [row["status"] for row in run["results"]] == ["error", "ok", "ok"]


def test_multiturn_restores_turn_boundary_and_prefills_only_suffix():
    model = FakeExecutor()
    engine = Engine(
        model,
        config=EngineConfig(prefill_chunk=2, prefill_priority=True),
        cache=CacheConfig(gpu_slots=0, ram_bytes=1 << 20),
    )
    first = engine.submit([1, 2, 3], max_tokens=4)
    drain(engine)
    prompt = [1, 2, 3] + first.output + [9]
    second = engine.submit(prompt, max_tokens=4)
    drain(engine)
    assert second.cached_tokens == len(first.prompt) + len(first.output) - 1
    assert engine.scheduler.stats["prefill_tokens"] == len(first.prompt) + 2
    assert engine.cache.stats["ram_hits"] == 1
    cold_model = FakeExecutor()
    cold_engine = Engine(cold_model)
    cold = cold_engine.submit(prompt, max_tokens=4)
    drain(cold_engine)
    assert second.output == cold.output
    cold_engine.close()
    engine.close()


def test_ram_eviction_demotes_to_ssd(tmp_path):
    model = FakeExecutor()
    layout = StateLayout.from_executor(model)

    def checkpoint(tokens, value):
        return make_checkpoint(
            namespace="n",
            model="m",
            layout=layout,
            tokens=np.array(tokens, dtype=np.int32),
            position=len(tokens),
            next_token=1,
            kind="prompt",
            state={
                block.name: bytes(block.nbytes)
                for block in layout.blocks
            },
            value=value,
        )

    first = checkpoint([1], 1)
    second = checkpoint([2], 2)
    ssd = SSDBackend(tmp_path, 1 << 20)
    ram = RamBackend(first.nbytes, on_evict=lambda key, value: ssd.put(key, value))
    ram.put(first.key, first)
    ram.put(second.key, second)
    assert first.key not in ram
    assert ssd.get(first.key).payload == first.payload
    ram.close()
    ssd.close()

def test_streaming_prefill_advances_host_positions_and_frame():
    from akas.execution.executor import Executor

    class StreamingExecutor:
        _execute_batch = Executor._execute_batch

        def __init__(self, read):
            self.positions = np.zeros(2, dtype=np.int32)
            self.last_frame = None
            self.read = read
            self.forwarded = False
            frame = SimpleNamespace(
                prepare=lambda slots, sequences, positions: None,
                forward=SimpleNamespace(run=lambda: None),
            )
            self.batches = SimpleNamespace(select=lambda *args, **kwargs: frame)

        def _materialize(self, slots):
            return None

        def _execute_streaming(self, frame, slots, sequences, active):
            return "streamed"

        def _run_streaming_forward(self, frame, active):
            self.forwarded = True

    for read in (True, False):
        executor = StreamingExecutor(read)
        result = executor._execute_batch(
            [0, 1],
            [[1, 2, 3], [4, 5]],
            3,
            read=read,
            streams={0: object()},
        )
        assert executor.last_frame is not None
        assert executor.positions.tolist() == [3, 2]
        if read:
            assert result == "streamed"
        else:
            assert result is None
            assert executor.forwarded


def test_radix_splits_and_merges_only_complete_prefixes():
    from akas.cache import PrefixIndex

    index = PrefixIndex()
    prefix = list(range(4097))
    a, b = prefix + [9, 10], prefix + [9, 11]
    index.add(a, "a")
    index.add(b, "b")
    index.add(prefix, "parent")
    index.add(prefix, "second")
    a[-1] = 99
    assert index.longest(prefix + [9, 10]) == "a"
    assert set(index.deepest(prefix + [9, 8])[1]) == {"parent", "second"}
    assert index.longest(prefix[:-1]) is None
    index.remove(a, "a")
    assert len(index) == 4
    index.discard("second")
    index.discard("parent")
    index.add(b, "a")
    assert index.longest(prefix + [9, 10]) is None
    index.remove(b, "b")
    assert list(index.entries(b + [1])) == [(len(b), "a")]
    index.discard("a")
    assert not index.root.children


def test_spacing_respects_capacity_bandwidth_replay_and_reuse():
    from akas.cache import checkpoint_interval

    def interval(**overrides):
        args = dict(
            chunk=256,
            snapshot_bytes=6_000_000,
            capacity_bytes=600_000_000,
            prefill_tokens_per_second=25000,
            write_bandwidth=2e9,
            read_bandwidth=2e9,
            history_bytes_per_token=6174,
        )
        return checkpoint_interval(131072, **{**args, **overrides})

    base = interval()
    assert base % 256 == 0 and base > 0
    assert interval(expected_hits=4) < base < interval(write_bandwidth=5e8)
    assert interval(prefill_tokens_per_second=50000) > base
    assert interval(read_bandwidth=250e6) > base
    assert interval(read_bandwidth=100e6) == interval(capacity_bytes=0) == 0
    assert interval(capacity_bytes=6_000_000) == 65536


@pytest.mark.parametrize("tier", ["ram", "ssd"])
def test_branch_replay_recovers_nearest_committed_state(tmp_path, tier):
    config = CacheConfig(
        gpu_slots=0,
        ram_bytes=0 if tier == "ssd" else 1 << 20,
        ssd_path=str(tmp_path) if tier == "ssd" else None,
        ssd_bytes=1 << 20,
        checkpoint_interval=4,
    )
    prompts = [list(range(13)), list(range(11)) + [51, 52], list(range(8))]
    predictions, computed, stats, _ = run_requests(config, prompts, limit=3)
    assert computed == 13 + 5
    assert stats["chunk_hits"] == 2
    assert stats["chunk_captures"] == 4
    for row, prompt in zip(predictions, prompts):
        cold, _, _, _ = run_requests(
            CacheConfig(checkpoint_interval=None), [prompt], limit=3
        )
        assert row == cold[0]
    if tier == "ssd":
        _, computed, _, _ = run_requests(config, [list(range(10)) + [55]])
        assert computed == 3


def test_lru_refresh_and_duplicate_demotion(tmp_path):
    from akas.requests import Request

    model = FakeExecutor()
    size = StateLayout.from_executor(model).nbytes + 4
    cache = CacheConfig(
        ram_bytes=2 * size,
        ssd_path=str(tmp_path),
        ssd_bytes=1 << 20,
        write_through=True,
    ).build(model)

    def add(token):
        request = Request([token], 1, slot=model.admit())
        key = cache.capture_prompt(
            model, request, model._apply(request.slot, request.prompt)
        )
        model.release(request.slot)
        return key

    a, b = add(1), add(2)
    original = {p: p.stat().st_ino for p in tmp_path.glob("*.akc")}
    assert cache.get(a)[1] == "ram"
    c = add(3)
    assert list(cache.ram.entries) == [a, c]
    assert list(cache.ssd.entries) == [b, a, c]
    assert {p: p.stat().st_ino for p in original} == original
    cache.warm_gpu(cache.get(a)[0])
    cache.discard(a)
    assert a not in cache.index and len(model.state.free_slots()) == model.capacity
    cache.close()


def test_sealkv_shared_extents_survive_eviction_and_restart(tmp_path):
    from akas.requests import Request
    from akas.quantization.kv.sealkv.definition import geometry

    model = FakeExecutor(context=1024)
    model.program = {"model_options": {"kv_dtype": "sealkv"}}
    fields = geometry(model.context)
    live = model.batches.states
    for plane in ("kc", "vc", "ks", "vs"):
        shape = (fields["sealed"], 32) if plane.endswith("c") else (fields["stride"],)
        live[f"blk.2.{plane}"] = Buffer(
            np.zeros((model.capacity, 2, *shape), dtype=np.uint8)
        )
    layout = StateLayout.from_executor(model)
    cache = CacheConfig(
        gpu_slots=0,
        ram_bytes=1 << 24,
        ssd_path=str(tmp_path),
        write_through=True,
        ssd_bytes=1 << 24,
        checkpoint_interval=1,
    ).build(model)
    request = Request(list(range(901)), 1, slot=model.admit())
    rng = np.random.default_rng(19)
    references = {}
    previous = 0
    for pos in (129, 384, 385, 400, 401, 800, 901):
        for part in (layout.snapshot(pos, previous=previous), layout.snapshot(pos)):
            for block in part.blocks:
                if block.ranges is None:
                    continue
                dest = live[block.name].values[request.slot].reshape(-1)
                for start, size in block.ranges:
                    dest[start : start + size] = rng.integers(
                        1, 255, size, dtype=np.uint8
                    )
        model._apply(request.slot, request.prompt[previous:pos])
        request.offset = pos
        if pos == len(request.prompt):
            key = cache.capture_prompt(model, request, 12)
        else:
            cache.checkpoint_chunk(request, 12, 1)
            key = request.cache_parent
        reference = model.export_state(request.slot, layout)
        references[key] = reference
        cp = cache.ram.peek(key)
        assert (
            cp.nbytes
            == sum(b.stored_bytes for b in layout.for_prefix(pos).blocks) + 4 * pos
        )
        restore_slot(model, cp.transfer_layout(layout), 1, cp.payload)
        assert export_slot(model, layout, 1) == reference
        previous = pos
    checkpoints = list(cache.ram.entries.values())
    assert len(checkpoints) == 7
    assert cache.ram.nbytes == sum(c.private_bytes for c in checkpoints) + sum(
        s.size for s in checkpoints[-1].segments
    )
    assert cache.ram.nbytes < sum(c.nbytes for c in checkpoints)
    assert cache.ssd.nbytes == sum(p.stat().st_size for p in tmp_path.iterdir())
    keys = list(references)
    for key in keys[:-2]:
        cache.discard(key)
    cache.close()
    disk = SSDBackend(tmp_path, 1 << 24)
    assert {c.key for c in disk.scan(mapped=True)} == set(keys[-2:])
    cp = disk.get(keys[-1], mapped=True)
    assert cp.segments
    for key in keys[-2:]:
        disk.discard(key)
    assert not list(tmp_path.iterdir()) and disk.nbytes == 0
    restore_slot(model, cp.transfer_layout(layout), 2, cp.payload)
    assert export_slot(model, layout, 2) == references[keys[-1]]
    for block in cp.transfer_layout(layout).kv_layers()[2]:
        staged = np.empty(block.stored_bytes, dtype="uint8")
        cp.payload[block.name].copy_into(staged)
        assert staged.tobytes() == bytes(cp.payload[block.name])
    disk.close()


def test_reused_slot_clears_sealed_rows_without_touching_neighbours():
    from akas.cache.transfer import clear_sealed_codes

    model = FakeExecutor(context=2048)
    codes = np.zeros((3, 2, 1664, 32), dtype=np.uint8)
    codes[0] = codes[2] = 11
    codes[1, :, :32] = 42
    model.batches.states["blk.0.kc"] = Buffer(codes)
    clear_sealed_codes(model, 1, 401)
    assert not codes[1].any()
    assert np.all(codes[[0, 2]] == 11)


def test_select_shorter_fast_prefix_before_opening_ssd(tmp_path):
    from akas.requests import Request

    model = FakeExecutor()
    cache = CacheConfig(
        gpu_slots=1,
        ssd_path=str(tmp_path),
        ssd_bytes=1 << 20,
        prefill_tokens_per_second=100,
        kv_bytes_per_token=10,
        ssd_fixed_seconds=0.06,
        ssd_bandwidth=1e6,
    ).build(model)
    layout = StateLayout.from_executor(model)
    tokens = list(range(13))

    def prefix(n):
        slot = model.admit()
        token = model._apply(slot, tokens[:n])
        state = model.export_state(slot, layout)
        model.release(slot)
        return make_checkpoint(
            namespace=cache.namespace,
            model=cache.model,
            tokens=tokens[:n],
            position=n,
            next_token=token,
            kind="prompt",
            layout=layout,
            state=state,
        )

    gpu, disk, host = prefix(8), prefix(12), prefix(9)
    cache.warm_gpu(gpu)
    cache.put(disk, tiers=("ssd",))
    for cp in (gpu, host):
        if cp is host:
            cache.put(host)
        request = Request(tokens, 1)
        request.slot, token = cache.admit_request(request)
        assert token is None and request.cached_tokens == cp.position
        assert disk.key not in cache.ram
        assert (
            model.export_state(request.slot, layout)["recurrent"]
            == cp.payload["recurrent"]
        )
        cache.finish_request(request, cancelled=True)
    cache.close()


def test_gpu_lru_refresh_preserves_recent_clone():
    from akas.requests import Request

    model = FakeExecutor(capacity=3)
    cache = CacheConfig(gpu_slots=2, ram_bytes=1 << 20).build(model)

    def warm(token):
        r = Request([token], 1, slot=model.admit())
        key = cache.capture_prompt(model, r, model._apply(r.slot, r.prompt))
        model.release(r.slot)
        cache.warm_gpu(r.cache_prompt_checkpoint)
        return key

    a, b = warm(10), warm(11)
    request = Request([10, 12], 1)
    request.slot, _ = cache.admit_request(request)
    cache.finish_request(request, cancelled=True)
    c = warm(12)
    assert {e.key for e in cache.gpu.values()} == {a, c}
    assert cache.locations[b] == {"ram"}
    cache.close()
